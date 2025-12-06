import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm
import copy
import os
import argparse
from datasets import load_dataset
import os
os.environ['KAGGLE_USERNAME'] = 'imoonahmadi'
os.environ['KAGGLE_KEY'] = 'KGAT_a4ff47ff0a81d5d1fa653dfe224b61f5'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Helpers: compute MI per head from a batch of attentions ----
def compute_head_mi_from_attention_batch(attn_batch):
    """
    attn_batch: tensor shape (B, num_heads, N, N) where attn_batch[b,h,i,j] = p(j | i) for that head.
    Returns: mi_total (H,), mi_per_query_token (H, N), mi_per_key_token (H, N)
    """
    eps = 1e-12
    B, H, N, _ = attn_batch.shape
    # average over batch to estimate p(j|i) per head: shape (H, N, N)
    cond = attn_batch.mean(dim=0)  # (H, N, N)

    # joint p(i,j) = p(i) * p(j|i) where p(i) is uniform (1/N)
    p_ij = (1.0 / N) * cond  # (H, N, N)

    # marginal p(j) = sum_i p(i,j)
    p_j_marg = p_ij.sum(dim=1, keepdim=True)  # (H, 1, N)

    # marginal p(i) = sum_j p(i,j)
    p_i_marg = p_ij.sum(dim=2, keepdim=True)  # (H, N, 1)

    # Expand for broadcasting in ratio_ij calculation
    p_i_marg_broadcast = p_i_marg.expand_as(p_ij) # p(I=i) marginalized from p_ij, (H,N,N)
    p_j_marg_broadcast = p_j_marg.expand_as(p_ij) # p(J=j) marginalized from p_ij, (H,N,N)

    # MI(I;J) = sum_i sum_j p(i,j) log(p(i,j) / (p(i)p(j)))
    ratio_ij = p_ij / (p_i_marg_broadcast * p_j_marg_broadcast + eps)
    mi_matrix = p_ij * torch.log2(ratio_ij + eps)  # (H, N, N)

    mi_total = mi_matrix.sum(dim=(1,2)).cpu().numpy()  # (H,) - I(I; J)
    mi_per_query_token = mi_matrix.sum(dim=2).cpu().numpy() # (H, N) - I(I_i; J)
    mi_per_key_token = mi_matrix.sum(dim=1).cpu().numpy()   # (H, N) - I(I; J_j)

    return mi_total, mi_per_query_token, mi_per_key_token

# ---- Utility: build head_mask tensor from selected heads ----
def build_head_mask(selected_layer_head_pairs, num_layers, num_heads):
    mask = torch.zeros((num_layers, num_heads), dtype=torch.float32)
    for (l,h,_) in selected_layer_head_pairs:
        mask[l,h] = 1.0
    return mask

# ---- New utility: remove specific head indices across ALL layers ----
def build_head_mask_remove_heads_all_layers(head_indices_to_remove, num_layers, num_heads):
    """
    head_indices_to_remove: iterable of head indices (e.g., [0, 3]) to remove from every layer.
    Returns head_mask with 1.0 for kept heads and 0.0 for removed heads, shape (num_layers, num_heads).
    """
    mask = torch.ones((num_layers, num_heads), dtype=torch.float32)
    for h in head_indices_to_remove:
        if h < 0 or h >= num_heads:
            raise ValueError(f"Head index out of range: {h} (num_heads={num_heads})")
        mask[:, h] = 0.0
    return mask

def register_head_mask_hooks(model, head_mask):
    """
    head_mask: tensor shape (num_layers, num_heads) values in {0,1} or [0,1]
    This will register forward hooks on every attention module to multiply attn_probs by head_mask[layer]
    Returns: list of handles to remove hooks later.
    """
    handles = []
    for layer_idx, block in enumerate(model.encoder.layer):
        att_module = block.attention
        
        # Store original forward method
        if not hasattr(att_module, "_orig_forward"):
            att_module._orig_forward = att_module.forward

        def make_forward(orig_forward, lidx):
            def new_forward(hidden_states, attention_mask=None):
                # Call original forward
                attention_output = orig_forward(hidden_states, attention_mask)
                
                # Apply head mask to attention probabilities
                # In BERT, attention probs are not directly returned, so we need to modify the internal computation
                # We'll modify the self-attention output directly
                B, N, H = hidden_states.shape
                num_heads = head_mask.shape[1]
                
                # Reshape and apply mask
                attention_output_reshaped = attention_output.view(B, N, num_heads, -1)
                mask = head_mask[lidx].to(attention_output_reshaped.device).view(1, 1, num_heads, 1)
                attention_output_masked = attention_output_reshaped * mask
                attention_output = attention_output_masked.view(B, N, -1)
                
                return attention_output
            return new_forward

        att_module.forward = make_forward(att_module._orig_forward, layer_idx)
        handles.append((att_module, layer_idx))
    return handles

def remove_head_mask_hooks(handles):
    # restore original forwards
    for att_module, layer_idx in handles:
        if hasattr(att_module, "_orig_forward"):
            att_module.forward = att_module._orig_forward
            delattr(att_module, "_orig_forward")

# ---- Extract attentions for a dataset (batched) ----
def extract_attentions(model, dataloader, max_batches=None):
    """
    Returns concatenated attentions: shape (total_examples, num_layers, num_heads, N, N)
    Modified for BERT architecture
    """
    model.eval()
    all_attn = []
    with torch.no_grad():
        for bidx, batch in enumerate(tqdm(dataloader)):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Get encoder outputs and manually extract attention
            encoder_output, _ = model.bert(input_ids, attention_mask)
            
            # For BERT, we need to manually capture attention from each layer
            # This requires modifying the BERT forward pass to return attention weights
            layer_attns = []
            hidden_states = model.bert.embeddings(input_ids)
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
            
            for layer in model.bert.encoder.layer:
                # Manually compute attention for this layer
                attention_output = layer.attention.self(
                    hidden_states, extended_attention_mask
                )
                # attention_output contains attention probabilities
                # We need to extract them from the self-attention computation
                layer_attns.append(attention_output)
                hidden_states = layer.attention.output(attention_output, hidden_states)
                hidden_states = layer.output(layer.intermediate(hidden_states), hidden_states)
            
            # Stack layer attentions: (B, L, H, N, N)
            batch_attn = torch.stack(layer_attns, dim=1)
            all_attn.append(batch_attn.cpu())
            
            if max_batches is not None and bidx+1 >= max_batches:
                break
                
    all_attn = torch.cat(all_attn, dim=0)  # (total, L, H, N, N)
    return all_attn

def _compute_attention_probs(layer, hidden_states, attention_mask):
    self_attn = layer.attention.self
    mixed_query_layer = self_attn.query(hidden_states)
    mixed_key_layer = self_attn.key(hidden_states)
    mixed_value_layer = self_attn.value(hidden_states)

    query_layer = self_attn.transpose_for_scores(mixed_query_layer)
    key_layer = self_attn.transpose_for_scores(mixed_key_layer)
    value_layer = self_attn.transpose_for_scores(mixed_value_layer)

    attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
    attention_scores = attention_scores / math.sqrt(self_attn.attention_head_size)
    attention_scores = attention_scores + attention_mask
    attention_probs = F.softmax(attention_scores, dim=-1)
    attention_probs = self_attn.dropout(attention_probs)
    return attention_probs

def compute_mi_during_extraction(model, dataloader, max_batches=None):
    """
    Compute MI incrementally without storing all attention matrices for BERT
    """
    model.eval()
    num_layers = len(model.bert.encoder.layer)
    num_heads = model.bert.encoder.layer[0].attention.self.num_attention_heads
    
    eps = 1e-12
    
    attn_sum = None
    total_samples = 0
    
    with torch.no_grad():
        for bidx, batch in enumerate(tqdm(dataloader)):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            hidden_states = model.bert.embeddings(input_ids)
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
            
            batch_size = input_ids.size(0)
            
            for layer_idx, layer in enumerate(model.bert.encoder.layer):
                attention_probs = _compute_attention_probs(layer, hidden_states, extended_attention_mask)
                
                if attn_sum is None:
                    seq_len = attention_probs.shape[-1]
                    attn_sum = torch.zeros((num_layers, num_heads, seq_len, seq_len), device=attention_probs.device)
                
                attn_sum[layer_idx] += attention_probs.sum(dim=0)
                
                hidden_states = layer(hidden_states, extended_attention_mask)
            
            total_samples += batch_size
            
            if max_batches is not None and bidx + 1 >= max_batches:
                break
    
    if attn_sum is None or total_samples == 0:
        raise RuntimeError("Failed to collect attention probabilities for MI computation.")
    
    cond = (attn_sum / total_samples).cpu()  # (L, H, N, N)
    N = cond.shape[-1]
    
    # MI computation
    p_ij = (1.0 / N) * cond
    p_j_marg = p_ij.sum(dim=2, keepdim=True)
    p_i_marg = p_ij.sum(dim=3, keepdim=True)
    
    p_i_marg_broadcast = p_i_marg.expand_as(p_ij)
    p_j_marg_broadcast = p_j_marg.expand_as(p_ij)
    
    ratio_ij = p_ij / (p_i_marg_broadcast * p_j_marg_broadcast + eps)
    mi_matrix = p_ij * torch.log2(ratio_ij + eps)
    
    mi_total = mi_matrix.sum(dim=(2, 3)).numpy()
    
    return mi_total, None, None

# ---- BERT classifier wrapper ----
class BertForSequenceClassification(nn.Module):
    def __init__(self, bert_model, num_classes=2):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(bert_model.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        _, pooled_output = self.bert(input_ids, attention_mask, token_type_ids)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits

# ---- Training loop for BERT ----
def _resolve_labels(batch):
    """
    Ensure a labels tensor exists for classification training/eval.
    Priority:
        1. explicit 'labels' key (already classification-ready)
        2. fall back to 'nsp_labels' from pretraining batches
        3. otherwise create dummy zeros tensor
    """
    if 'labels' in batch:
        return batch['labels']
    if 'nsp_labels' in batch:
        return batch['nsp_labels']
    batch_size = batch['input_ids'].shape[0]
    return torch.zeros(batch_size, dtype=torch.long)


def train_bert(model, train_loader, val_loader, epochs=5, lr=1e-4):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # Learning rate scheduler with warmup and cosine decay
    total_steps = len(train_loader) * epochs
    warmup_steps = int(0.1 * total_steps)
    
    # Use a step-based approach for warmup + cosine decay
    def get_lr_multiplier(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    
    # We'll manually update LR each step
    base_lr = lr
    
    # Track training history
    train_losses = []
    val_losses = []
    val_accs = []
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = _resolve_labels(batch).to(device)
            
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Update learning rate (warmup + decay)
            current_step = epoch * len(train_loader) + batch_idx + 1
            new_lr = base_lr * get_lr_multiplier(current_step)
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
            
            epoch_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{epoch_loss/num_batches:.4f}',
                'lr': f'{current_lr:.2e}'
            })
        
        avg_train_loss = epoch_loss / num_batches
        train_losses.append(avg_train_loss)
        
        # Validation
        val_acc, val_loss = evaluate_bert(model, val_loader, return_loss=True)
        val_accs.append(val_acc)
        val_losses.append(val_loss)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Track best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"  -> New best validation accuracy: {best_val_acc:.4f}")
    
    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.4f}")
    print(f"Final train loss: {train_losses[-1]:.4f}, Final val loss: {val_losses[-1]:.4f}")
    
    return model, {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_accs': val_accs,
        'best_val_acc': best_val_acc
    }

def evaluate_bert(model, dataloader, return_loss=False):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = _resolve_labels(batch).to(device)
            
            logits = model(input_ids, attention_mask)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            if return_loss:
                loss = criterion(logits, labels)
                total_loss += loss.item() * labels.size(0)
    
    accuracy = correct / total
    if return_loss:
        avg_loss = total_loss / total
        return accuracy, avg_loss
    return accuracy

_DATASET_CACHE = None


def _get_dataset_split(split: str, dataset_name="amazon_polarity", target_size=1000000):
    """
    Load a large text classification dataset (Amazon Polarity has 3.6M samples).
    Subset to target_size samples for training.
    """
    global _DATASET_CACHE
    if _DATASET_CACHE is None:
        print(f"Loading {dataset_name} dataset via datasets.load_dataset(...)")
        dataset = load_dataset(dataset_name)
        _DATASET_CACHE = {}
        
        # For train split, subset to target_size
        if "train" in dataset:
            train_data = dataset["train"]
            if len(train_data) > target_size:
                print(f"Subsetting train split from {len(train_data)} to {target_size} samples...")
                indices = torch.randperm(len(train_data))[:target_size].tolist()
                _DATASET_CACHE["train"] = train_data.select(indices)
            else:
                _DATASET_CACHE["train"] = train_data
            print(f"Train split size: {len(_DATASET_CACHE['train'])}")
        
        # For test split, use up to 100k samples
        if "test" in dataset:
            test_data = dataset["test"]
            test_size = min(100000, len(test_data))
            if len(test_data) > test_size:
                indices = torch.randperm(len(test_data))[:test_size].tolist()
                _DATASET_CACHE["test"] = test_data.select(indices)
            else:
                _DATASET_CACHE["test"] = test_data
            print(f"Test split size: {len(_DATASET_CACHE['test'])}")
    
    if split not in _DATASET_CACHE:
        raise ValueError(f"Unknown split '{split}'. Available splits: {list(_DATASET_CACHE.keys())}")
    return _DATASET_CACHE[split]


class TextClassificationDataset(Dataset):
    def __init__(self, hf_split, tokenizer, max_length=256, subset_size=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.dataset = hf_split
        
        # Detect text and label field names
        if len(self.dataset) > 0:
            sample = self.dataset[0]
            available_fields = list(sample.keys())
            
            # Detect text field (common variations: "text", "content", "sentence", "review")
            self.text_field = None
            for field_name in ["content", "text", "sentence", "review", "title"]:
                if field_name in sample:
                    self.text_field = field_name
                    break
            if self.text_field is None:
                # Try to find any string field that's not a label field
                for field_name in sample.keys():
                    if field_name not in ["label", "labels"] and isinstance(sample[field_name], str):
                        self.text_field = field_name
                        break
            if self.text_field is None:
                raise ValueError(f"Could not find text field in dataset. Available fields: {available_fields}")
            
            # Detect label field
            self.label_field = None
            for field_name in ["label", "labels"]:
                if field_name in sample:
                    self.label_field = field_name
                    break
            if self.label_field is None:
                raise ValueError(f"Could not find label field in dataset. Available fields: {available_fields}")
            
            print(f"Using text field: '{self.text_field}', label field: '{self.label_field}'")

        if subset_size is not None:
            if subset_size <= 0:
                raise ValueError("subset_size must be > 0")
            if subset_size < len(self.dataset):
                indices = torch.randperm(len(self.dataset))[:subset_size].tolist()
                self.dataset = self.dataset.select(indices)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        text = example[self.text_field]
        label = example[self.label_field]

        encoding = self.tokenizer.encode(
            text,
            max_length=self.max_length,
            padding=True,
            truncation=True,
        )

        # tokenizer.encode returns tensors with batch dimension 1
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        token_type_ids = encoding["token_type_ids"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "labels": torch.tensor(label, dtype=torch.long),
        }


def classification_collate_fn(batch):
    max_len = max(item["input_ids"].size(0) for item in batch)

    def _pad(tensor, pad_len):
        if pad_len <= 0:
            return tensor
        return torch.cat([tensor, torch.zeros(pad_len, dtype=torch.long)], dim=0)

    batched = {
        "input_ids": [],
        "attention_mask": [],
        "token_type_ids": [],
        "labels": [],
    }

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len - seq_len

        batched["input_ids"].append(_pad(item["input_ids"], pad_len))
        batched["attention_mask"].append(_pad(item["attention_mask"], pad_len))
        batched["token_type_ids"].append(_pad(item["token_type_ids"], pad_len))
        batched["labels"].append(item["labels"])

    for key in ["input_ids", "attention_mask", "token_type_ids", "labels"]:
        batched[key] = torch.stack(batched[key])

    return batched


def get_text_classification_dataset(tokenizer=None, train=True, subset_size=None, max_length=256):
    """
    Build dataset for product titles classification from Kaggle.
    """
    from bert_training import WikiTextTokenizer
    
    if tokenizer is None:
        tokenizer = WikiTextTokenizer()
    
    # Load dataset from CSV files
    if train:
        csv_path = "/home/taji/Desktop/whisper_identification/MI_attention/data/product_titles/train.csv"
    else:
        csv_path = "/home/taji/Desktop/whisper_identification/MI_attention/data/product_titles/test.csv"
    
    # Load and preprocess data
    import pandas as pd
    
    if not os.path.exists(csv_path):
        # If files don't exist, download from the URL
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    # The dataset has columns: 'product_title' and 'Category'
    # Convert to list of dictionaries
    dataset_list = []
    for _, row in df.iterrows():
        dataset_list.append({
            'text': row['product_title'],
            'label': row['Category']  # Assuming column name is 'Category'
        })
    
    # Create a custom dataset
    class ProductTitlesDataset(Dataset):
        def __init__(self, data_list, tokenizer, max_length=256):
            self.data = data_list
            self.tokenizer = tokenizer
            self.max_length = max_length
            # Get unique labels and create mapping
            self.labels = sorted(list(set(item['label'] for item in data_list)))
            self.label_to_id = {label: idx for idx, label in enumerate(self.labels)}
            self.id_to_label = {idx: label for idx, label in enumerate(self.labels)}
            print(f"Found {len(self.labels)} unique labels")
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            item = self.data[idx]
            text = item['text']
            label = item['label']
            
            # Tokenize
            encoding = self.tokenizer.encode(
                text,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
            )
            
            return {
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
                "token_type_ids": encoding["token_type_ids"].squeeze(0),
                "labels": torch.tensor(self.label_to_id[label], dtype=torch.long),
            }
    
    # Create dataset
    dataset = ProductTitlesDataset(dataset_list, tokenizer, max_length=max_length)
    
    # Apply subset if needed
    if subset_size is not None and subset_size < len(dataset):
        indices = torch.randperm(len(dataset))[:subset_size].tolist()
        from torch.utils.data import Subset
        dataset = Subset(dataset, indices)
    
    return dataset, dataset.labels  # Return labels info for classifier
import pandas as pd
import kagglehub

def download_and_prepare_dataset():
    """
    Download and prepare the product titles dataset from Kaggle.
    """
    data_dir = "/home/taji/Desktop/whisper_identification/MI_attention/data/product_titles"
    os.makedirs(data_dir, exist_ok=True)
    
    # Check if data already exists
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    
    if os.path.exists(train_path) and os.path.exists(test_path):
        print("Dataset already exists. Skipping download.")
        return
    
    print("Downloading product titles dataset from Kaggle...")
    try:
        # Download using kagglehub
        path = kagglehub.dataset_download("asaniczka/product-titles-text-classification")
        print(f"Dataset downloaded to: {path}")
        
        # The dataset should contain train.csv and test.csv
        # You may need to copy them to your data directory
        import shutil
        import glob
        
        # Find CSV files
        csv_files = glob.glob(os.path.join(path, "*.csv"))
        for csv_file in csv_files:
            filename = os.path.basename(csv_file)
            dest_path = os.path.join(data_dir, filename)
            shutil.copy2(csv_file, dest_path)
            print(f"Copied {filename} to {dest_path}")
            
    except Exception as e:
        print(f"Failed to download dataset: {e}")
        print("Please download manually from:")
        print("https://www.kaggle.com/datasets/asaniczka/product-titles-text-classification")
        print(f"And place train.csv and test.csv in {data_dir}")
# def phase_train_full(train_epochs, lr, batch_size):
#     """
#     Phase 1: Train a BERT model from scratch, analyze MI, and save weights and mask.
#     """
#     print(f"--- Part 1: Training a full BERT model from scratch for {train_epochs} epochs ---")
    
#     # Import your BERT components
#     from bert_training import BertConfig, BertModel, WikiTextTokenizer
    
#     # Initialize BERT
#     config = BertConfig()
#     full_base_bert = BertModel(config).to(device)
#     full_model = BertForSequenceClassification(bert_model=full_base_bert, num_classes=2)
    
#     # Initialize tokenizer
#     tokenizer = WikiTextTokenizer()
    
#     # Get data loaders (defensive) - using 1M sample dataset
#     print("Loading 1M sample text classification dataset (Amazon Polarity)...")
#     train_ds = get_text_classification_dataset(tokenizer, train=True, subset_size=None, target_size=1000000)
#     val_ds = get_text_classification_dataset(tokenizer, train=False, subset_size=None, target_size=100000)

#     # Diagnostics
#     def _safe_len(ds):
#         try:
#             return len(ds)
#         except Exception:
#             return 0

#     print("TRAIN DS:", train_ds)
#     print("len(train_ds) =", _safe_len(train_ds))
#     print("VAL   DS:", val_ds)
#     print("len(val_ds)   =", _safe_len(val_ds))

#     if _safe_len(train_ds) == 0:
#         raise RuntimeError("Training dataset is empty (len==0). Dataset split failed to load.")

#     if _safe_len(val_ds) == 0:
#         raise RuntimeError("Validation dataset is empty (len==0). Dataset split failed to load.")

#     # Create DataLoaders using num_workers=0 (safer)
#     train_loader = DataLoader(
#         train_ds,
#         batch_size=batch_size,
#         shuffle=True,
#         num_workers=0,
#         collate_fn=classification_collate_fn,
#     )
#     val_loader = DataLoader(
#         val_ds,
#         batch_size=batch_size * 2,
#         shuffle=False,
#         num_workers=0,
#         collate_fn=classification_collate_fn,
#     )

#     print(f"Created train DataLoader with {len(train_ds)} samples and batch size {batch_size}")
#     print(f"Created val   DataLoader with {len(val_ds)} samples and batch size {batch_size*2}")

#     # Train the full model
#     full_model, train_history = train_bert(full_model, train_loader, val_loader, epochs=train_epochs, lr=lr)
#     full_model_acc = evaluate_bert(full_model, val_loader)
#     print(f"Full model baseline accuracy: {full_model_acc:.4f}")
    
#     # Save training history
#     import json
#     with open("training_history.json", "w") as f:
#         json.dump({
#             'train_losses': train_history['train_losses'],
#             'val_losses': train_history['val_losses'],
#             'val_accs': train_history['val_accs'],
#             'best_val_acc': float(train_history['best_val_acc'])
#         }, f, indent=2)
#     print("Saved training history to training_history.json")
    
#     # Analyze MI
#     print("\n--- Part 2: Analyzing Mutual Information and saving artifacts ---")
#     mi_ds = get_text_classification_dataset(tokenizer, train=True, subset_size=1000)
#     mi_loader = DataLoader(
#         mi_ds,
#         batch_size=4,
#         shuffle=False,
#         num_workers=2,
#         collate_fn=classification_collate_fn,
#     )
    
#     print("Computing MI incrementally...")
#     mi_total, _, _ = compute_mi_during_extraction(full_model, mi_loader, max_batches=None)
    
#     # Save results
#     torch.save(full_model.state_dict(), "full_bert_baseline.pth")
#     np.save("mi_total_bert.npy", mi_total)
#     print("Saved full BERT model weights to full_bert_baseline.pth")
#     print("Saved MI scores to mi_total_bert.npy")
    
#     # Print MI statistics
#     print(f"MI statistics - Min: {mi_total.min():.4f}, Max: {mi_total.max():.4f}, Mean: {mi_total.mean():.4f}")
def phase_train_full(train_epochs, lr, batch_size):
    """
    Phase 1: Train a BERT model from scratch, analyze MI, and save weights and mask.
    """
    print(f"--- Part 1: Training a full BERT model from scratch for {train_epochs} epochs ---")
    
    # Import your BERT components
    from bert_training import BertConfig, BertModel, WikiTextTokenizer
    
    # Initialize tokenizer
    tokenizer = WikiTextTokenizer()
    
    # Get data loaders - for product titles dataset
    print("Loading product titles classification dataset...")
    train_ds, train_labels = get_text_classification_dataset(tokenizer, train=True, subset_size=None)
    val_ds, val_labels = get_text_classification_dataset(tokenizer, train=False, subset_size=None)
    
    # Initialize BERT with correct number of classes
    num_classes = len(train_labels)
    print(f"Number of classes: {num_classes}")
    
    config = BertConfig()
    full_base_bert = BertModel(config).to(device)
    full_model = BertForSequenceClassification(bert_model=full_base_bert, num_classes=num_classes)
    
    # Diagnostics
    print(f"TRAIN DS: {len(train_ds)} samples")
    print(f"VAL DS: {len(val_ds)} samples")
    print(f"Labels: {train_labels}")
    
    if len(train_ds) == 0:
        raise RuntimeError("Training dataset is empty (len==0).")
    
    if len(val_ds) == 0:
        raise RuntimeError("Validation dataset is empty (len==0).")
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=classification_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=2,
        collate_fn=classification_collate_fn,
    )
    
    print(f"Created train DataLoader with {len(train_ds)} samples and batch size {batch_size}")
    print(f"Created val DataLoader with {len(val_ds)} samples and batch size {batch_size*2}")
    
    # Train the full model
    full_model, train_history = train_bert(full_model, train_loader, val_loader, epochs=train_epochs, lr=lr)
    full_model_acc = evaluate_bert(full_model, val_loader)
    print(f"Full model baseline accuracy: {full_model_acc:.4f}")
    
    # Save training history
    import json
    with open("training_history.json", "w") as f:
        json.dump({
            'train_losses': train_history['train_losses'],
            'val_losses': train_history['val_losses'],
            'val_accs': train_history['val_accs'],
            'best_val_acc': float(train_history['best_val_acc']),
            'num_classes': num_classes,
            'labels': train_labels
        }, f, indent=2)
    print("Saved training history to training_history.json")
    
    # Analyze MI
    print("\n--- Part 2: Analyzing Mutual Information and saving artifacts ---")
    mi_ds, _ = get_text_classification_dataset(tokenizer, train=True, subset_size=1000)
    mi_loader = DataLoader(
        mi_ds,
        batch_size=4,
        shuffle=False,
        num_workers=2,
        collate_fn=classification_collate_fn,
    )
    
    print("Computing MI incrementally...")
    mi_total, _, _ = compute_mi_during_extraction(full_model, mi_loader, max_batches=None)
    
    # Save results
    torch.save(full_model.state_dict(), "full_bert_baseline.pth")
    np.save("mi_total_bert.npy", mi_total)
    print("Saved full BERT model weights to full_bert_baseline.pth")
    print("Saved MI scores to mi_total_bert.npy")
    
    # Print MI statistics
    print(f"MI statistics - Min: {mi_total.min():.4f}, Max: {mi_total.max():.4f}, Mean: {mi_total.mean():.4f}")
    
    # Return labels info for next phase
    return num_classes, train_labels
# def phase_retrain_pruned(train_epochs, lr, batch_size, mi_threshold):
#     """
#     Phase 2: Load a pruning mask, create a new pruned BERT model, and retrain from scratch.
#     """
#     print(f"--- Part 3: Pruning BERT heads with MI < {mi_threshold} and retraining ---")
    
#     # Load the MI scores from Phase 1
#     if not os.path.exists("mi_total_bert.npy"):
#         print("Error: mi_total_bert.npy not found. Please run Phase 1 first.")
#         return
    
#     mi_total = np.load("mi_total_bert.npy")
    
#     # Import your BERT components
#     from bert_training import BertConfig, BertModel, WikiTextTokenizer
    
#     config = BertConfig()
#     num_layers = config.num_hidden_layers
#     num_heads = config.num_attention_heads
    
#     # Create head mask based on MI threshold
#     heads_to_keep_mask = torch.tensor(mi_total >= mi_threshold, dtype=torch.float32).to(device)
#     total_heads = num_layers * num_heads
#     num_kept_heads = int(heads_to_keep_mask.sum().item())
#     num_pruned = total_heads - num_kept_heads
#     print(f"Pruning {num_pruned} heads ({num_pruned / total_heads:.2%}). {num_kept_heads} heads will be kept.")
    
#     # Create and train the new pruned model from scratch
#     pruned_base_bert = BertModel(config).to(device)
#     handles = register_head_mask_hooks(pruned_base_bert, heads_to_keep_mask)
    
#     pruned_model = BertForSequenceClassification(bert_model=pruned_base_bert, num_classes=2)
    
#     # Initialize tokenizer
#     tokenizer = WikiTextTokenizer()
    
#     # Get data loaders
#     train_ds = get_text_classification_dataset(tokenizer, train=True, subset_size=None, target_size=1000000)
#     val_ds = get_text_classification_dataset(tokenizer, train=False, subset_size=None, target_size=100000)
#     train_loader = DataLoader(
#         train_ds,
#         batch_size=batch_size,
#         shuffle=True,
#         num_workers=2,
#         collate_fn=classification_collate_fn,
#     )
#     val_loader = DataLoader(
#         val_ds,
#         batch_size=batch_size * 2,
#         shuffle=False,
#         num_workers=2,
#         collate_fn=classification_collate_fn,
#     )
    
#     print(f"Retraining pruned BERT model for {train_epochs} epochs...")
#     train_bert(pruned_model, train_loader, val_loader, epochs=train_epochs, lr=lr)
#     pruned_model_acc = evaluate_bert(pruned_model, val_loader)
    
#     print("\n" + "="*30)
#     print("---      PRUNED BERT MODEL RESULTS      ---")
#     print("="*30)
#     print(f"Pruned model accuracy: {pruned_model_acc:.4f}")
    
#     # Clean up hooks
#     remove_head_mask_hooks(handles)
def phase_retrain_pruned(train_epochs, lr, batch_size, mi_threshold, num_classes=None):
    """
    Phase 2: Load a pruning mask, create a new pruned BERT model, and retrain from scratch.
    """
    print(f"--- Part 3: Pruning BERT heads with MI < {mi_threshold} and retraining ---")
    
    # Load the MI scores from Phase 1
    if not os.path.exists("mi_total_bert.npy"):
        print("Error: mi_total_bert.npy not found. Please run Phase 1 first.")
        return
    
    mi_total = np.load("mi_total_bert.npy")
    
    # Import your BERT components
    from bert_training import BertConfig, BertModel, WikiTextTokenizer
    
    config = BertConfig()
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    
    # Create head mask based on MI threshold
    heads_to_keep_mask = torch.tensor(mi_total >= mi_threshold, dtype=torch.float32).to(device)
    total_heads = num_layers * num_heads
    num_kept_heads = int(heads_to_keep_mask.sum().item())
    num_pruned = total_heads - num_kept_heads
    print(f"Pruning {num_pruned} heads ({num_pruned / total_heads:.2%}). {num_kept_heads} heads will be kept.")
    
    # Initialize tokenizer
    tokenizer = WikiTextTokenizer()
    
    # Get data loaders
    train_ds, train_labels = get_text_classification_dataset(tokenizer, train=True, subset_size=None)
    val_ds, _ = get_text_classification_dataset(tokenizer, train=False, subset_size=None)
    
    # If num_classes wasn't passed, infer from dataset
    if num_classes is None:
        num_classes = len(train_labels)
    
    # Create and train the new pruned model from scratch
    pruned_base_bert = BertModel(config).to(device)
    handles = register_head_mask_hooks(pruned_base_bert, heads_to_keep_mask)
    
    pruned_model = BertForSequenceClassification(bert_model=pruned_base_bert, num_classes=num_classes)
    
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=classification_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=2,
        collate_fn=classification_collate_fn,
    )
    
    print(f"Retraining pruned BERT model for {train_epochs} epochs...")
    train_bert(pruned_model, train_loader, val_loader, epochs=train_epochs, lr=lr)
    pruned_model_acc = evaluate_bert(pruned_model, val_loader)
    
    print("\n" + "="*30)
    print("---      PRUNED BERT MODEL RESULTS      ---")
    print("="*30)
    print(f"Pruned model accuracy: {pruned_model_acc:.4f}")
    
    # Clean up hooks
    remove_head_mask_hooks(handles)
def main():
    parser = argparse.ArgumentParser(description="BERT Head Pruning Experiment")
    parser.add_argument('--phase', type=str, required=True, choices=['train_full', 'retrain_pruned', 'download_data'],
                        help="The phase of the experiment to run.")
    parser.add_argument('--train_epochs', type=int, default=5, help="Number of epochs to train.")
    parser.add_argument('--lr', type=float, default=5e-5, help="Learning rate.")
    parser.add_argument('--batch_size', type=int, default=16, help="Batch size for training.")
    parser.add_argument('--mi_threshold', type=float, default=0.05,
                        help="MI threshold for pruning in the retrain_pruned phase.")
    
    args = parser.parse_args()
    
    if args.phase == 'download_data':
        download_and_prepare_dataset()
    elif args.phase == 'train_full':
        phase_train_full(args.train_epochs, args.lr, args.batch_size)
    elif args.phase == 'retrain_pruned':
        phase_retrain_pruned(args.train_epochs, args.lr, args.batch_size, args.mi_threshold)

if __name__ == "__main__":
    main()