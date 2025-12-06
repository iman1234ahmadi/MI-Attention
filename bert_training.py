import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
from torch.utils.data import Dataset, DataLoader
import random
import os
import zipfile
import requests
from tqdm import tqdm
import tarfile

# BERT Configuration
class BertConfig:
    def __init__(self):
        self.vocab_size = 30522  # BERT base vocabulary size
        self.hidden_size = 768
        self.num_hidden_layers = 12  # Reduced for faster training
        self.num_attention_heads = 12
        self.intermediate_size = 2048
        self.hidden_dropout_prob = 0.1
        self.attention_probs_dropout_prob = 0.1
        self.max_position_embeddings = 512
        self.type_vocab_size = 2
        self.initializer_range = 0.02

config = BertConfig()

# Alternative: Use direct file download without zip
def download_wikitext2():
    data_dir = 'data/wikitext-2'
    os.makedirs(data_dir, exist_ok=True)
    
    # Direct download of the training file
    train_url = 'https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt'
    train_path = os.path.join(data_dir, 'train.txt')
    
    if not os.path.exists(train_path):
        print("Downloading WikiText-2 training data...")
        try:
            response = requests.get(train_url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            with open(train_path, 'wb') as f, tqdm(
                desc="Downloading",
                total=total_size,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
            ) as pbar:
                for data in response.iter_content(chunk_size=8192):
                    size = f.write(data)
                    pbar.update(size)
            print("Download completed successfully!")
        except Exception as e:
            print(f"Download failed: {e}")
            # Create a simple fallback dataset
            create_fallback_dataset(data_dir)
    
    return data_dir

def create_fallback_dataset(data_dir):
    """Create a simple fallback dataset if download fails"""
    print("Creating fallback dataset...")
    fallback_text = """
    Machine learning is a method of data analysis that automates analytical model building.
    It is a branch of artificial intelligence based on the idea that systems can learn from data.
    Deep learning is part of a broader family of machine learning methods based on artificial neural networks.
    Natural language processing enables computers to understand human language.
    Transformers have revolutionized natural language processing tasks.
    BERT is a transformer based model designed for natural language understanding.
    Pretraining involves training a model on large amounts of text data.
    Fine tuning adapts pretrained models to specific tasks.
    Attention mechanisms allow models to focus on relevant parts of input.
    Self attention enables models to weigh the importance of different words.
    Language models predict the probability of word sequences.
    Transfer learning uses knowledge from one task to improve another.
    Word embeddings represent words as vectors in high dimensional space.
    Tokenization splits text into smaller units called tokens.
    Vocabulary is the set of all unique tokens in a dataset.
    """
    
    train_path = os.path.join(data_dir, 'train.txt')
    with open(train_path, 'w') as f:
        f.write(fallback_text)
    
    return data_dir

def read_wiki(data_dir):
    """Read WikiText-2 dataset and split into paragraphs"""
    file_name = os.path.join(data_dir, 'train.txt')
    
    try:
        with open(file_name, 'r', encoding='utf-8') as f:
            content = f.read()
    except UnicodeDecodeError:
        with open(file_name, 'r', encoding='latin-1') as f:
            content = f.read()
    
    raw_paragraphs = content.split('\n\n')
    
    paragraphs = []
    for raw_para in raw_paragraphs:
        if raw_para.strip():
            # Split into sentences (simple approach)
            sentences = []
            current_sentence = []
            
            for line in raw_para.split('\n'):
                line = line.strip()
                if line:
                    # Simple sentence splitting by period
                    line_sentences = [s.strip() for s in line.split('.') if s.strip()]
                    sentences.extend(line_sentences)
            
            # Filter out very short sentences
            valid_sentences = [s for s in sentences if len(s.split()) >= 3 and len(s) > 10]
            if len(valid_sentences) >= 2:
                paragraphs.append(valid_sentences)
    
    print(f"Loaded {len(paragraphs)} paragraphs with {sum(len(p) for p in paragraphs)} total sentences")
    return paragraphs

# BERT Model Components
class BertEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    def forward(self, input_ids, token_type_ids=None):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        
        words_embeddings = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        
        embeddings = words_embeddings + position_embeddings + token_type_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        
    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, hidden_states, attention_mask):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)
        
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)
        
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        return context_layer

class BertSelfOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states

class BertAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self = BertSelfAttention(config)
        self.output = BertSelfOutput(config)
        
    def forward(self, hidden_states, attention_mask):
        self_outputs = self.self(hidden_states, attention_mask)
        attention_output = self.output(self_outputs, hidden_states)
        return attention_output

class BertIntermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = nn.GELU()
        
    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states

class BertOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states

class BertLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = BertAttention(config)
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)
        
    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output

class BertEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList([BertLayer(config) for _ in range(config.num_hidden_layers)])
        
    def forward(self, hidden_states, attention_mask):
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
        return hidden_states

class BertPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()
        
    def forward(self, hidden_states):
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output

class BertModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        self.hidden_size = 768
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        
        embedding_output = self.embeddings(input_ids, token_type_ids)
        encoder_output = self.encoder(embedding_output, extended_attention_mask)
        pooled_output = self.pooler(encoder_output)
        
        return encoder_output, pooled_output

# BERT Pretraining Heads
class BertMLMHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.GELU()
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=1e-12)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size)
        
    def forward(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        hidden_states = self.decoder(hidden_states)
        return hidden_states

class BertNSPHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_relationship = nn.Linear(config.hidden_size, 2)
        
    def forward(self, pooled_output):
        return self.seq_relationship(pooled_output)

class BertForPreTraining(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert = BertModel(config)
        self.mlm_head = BertMLMHead(config)
        self.nsp_head = BertNSPHead(config)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        encoder_output, pooled_output = self.bert(input_ids, attention_mask, token_type_ids)
        
        # MLM predictions
        mlm_scores = self.mlm_head(encoder_output)
        # NSP predictions
        nsp_scores = self.nsp_head(pooled_output)
        
        return mlm_scores, nsp_scores
# In the WikiTextTokenizer class, add more common words relevant to product titles
def _build_basic_vocab(self):
    # Add special tokens (same as before)
    special_tokens = {
        '[PAD]': 0, '[UNK]': 100, '[CLS]': 101, 
        '[SEP]': 102, '[MASK]': 103
    }
    
    for word, idx in special_tokens.items():
        self.word_to_id[word] = idx
        self.id_to_word[idx] = word
    
    # Add common words for product titles
    common_words = [
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
        'for', 'of', 'with', 'by', 'from', 'as', 'is', 'are', 'was', 'were',
        'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can',
        # Common in product titles
        'new', 'original', 'genuine', 'official', 'premium', 'quality',
        'high', 'best', 'professional', 'wireless', 'bluetooth', 'usb',
        'charger', 'cable', 'case', 'cover', 'protector', 'screen',
        'battery', 'power', 'adapter', 'headphones', 'earphones', 'speaker',
        'phone', 'smartphone', 'tablet', 'laptop', 'computer', 'pc',
        'gaming', 'game', 'controller', 'keyboard', 'mouse', 'monitor',
        'tv', 'television', 'camera', 'digital', 'video', 'audio',
        'black', 'white', 'red', 'blue', 'green', 'yellow', 'silver', 'gold',
        'large', 'small', 'medium', 'size', 'big', 'little', 'mini',
        'pack', 'set', 'kit', 'bundle', 'combo', 'pair', 'single',
        'men', 'women', 'kids', 'children', 'baby', 'adult',
        'shirt', 't-shirt', 'pants', 'jeans', 'dress', 'shoes', 'sneakers',
        'bag', 'backpack', 'purse', 'wallet', 'watch', 'jewelry',
        'home', 'kitchen', 'bathroom', 'bedroom', 'living', 'room',
        'car', 'auto', 'vehicle', 'motor', 'engine', 'tire',
        'book', 'novel', 'magazine', 'paper', 'pen', 'pencil',
        'food', 'drink', 'water', 'coffee', 'tea', 'juice',
        'health', 'beauty', 'cosmetic', 'skin', 'hair', 'face',
        'sports', 'fitness', 'exercise', 'yoga', 'gym', 'running',
        'toy', 'game', 'puzzle', 'lego', 'doll', 'action', 'figure'
    ]
    
    current_id = 104
    for word in common_words:
        self.word_to_id[word] = current_id
        self.id_to_word[current_id] = word
        current_id += 1
# Improved Tokenizer
class WikiTextTokenizer:
    def __init__(self, vocab_size=30000):
        self.vocab_size = vocab_size
        self.cls_token = 101
        self.sep_token = 102
        self.pad_token = 0
        self.mask_token = 103
        self.unk_token = 100
        
        # Build vocabulary from common words
        self.word_to_id = {}
        self.id_to_word = {}
        self._build_basic_vocab()
    
    def _build_basic_vocab(self):
        # Add special tokens
        special_tokens = {
            '[PAD]': 0, '[UNK]': 100, '[CLS]': 101, 
            '[SEP]': 102, '[MASK]': 103
        }
        
        for word, idx in special_tokens.items():
            self.word_to_id[word] = idx
            self.id_to_word[idx] = word
        
        # Add common words
        common_words = [
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'of', 'with', 'by', 'from', 'as', 'is', 'are', 'was', 'were',
            'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can'
        ]
        
        current_id = 104
        for word in common_words:
            self.word_to_id[word] = current_id
            self.id_to_word[current_id] = word
            current_id += 1
    
    def tokenize(self, text):
        """Simple word-level tokenization with fallback to UNK"""
        words = text.lower().split()
        tokens = []
        for word in words:
            # Clean the word
            word = ''.join(c for c in word if c.isalnum())
            if not word:
                continue
                
            if word in self.word_to_id:
                tokens.append(self.word_to_id[word])
            else:
                # Use hash-based fallback
                token_id = abs(hash(word)) % (self.vocab_size - 200) + 200
                tokens.append(token_id)
        return tokens
    
    def encode(self, text, max_length=128, padding=True, truncation=True):
        tokens = [self.cls_token] + self.tokenize(text) + [self.sep_token]
        
        if truncation and len(tokens) > max_length:
            tokens = tokens[:max_length-1] + [self.sep_token]
        
        input_ids = tokens
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * len(input_ids)
        
        if padding and len(input_ids) < max_length:
            pad_length = max_length - len(input_ids)
            input_ids = input_ids + [self.pad_token] * pad_length
            attention_mask = attention_mask + [0] * pad_length
            token_type_ids = token_type_ids + [0] * pad_length
        
        return {
            'input_ids': torch.tensor([input_ids], dtype=torch.long),
            'attention_mask': torch.tensor([attention_mask], dtype=torch.long),
            'token_type_ids': torch.tensor([token_type_ids], dtype=torch.long)
        }

# Dataset for BERT Pretraining with padding
class BertPretrainingDataset(Dataset):
    def __init__(self, paragraphs, tokenizer, max_length=128, mlm_probability=0.15):
        self.paragraphs = paragraphs
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mlm_probability = mlm_probability
        self.examples = self._create_examples()
    
    def _create_examples(self):
        examples = []
        for paragraph in self.paragraphs:
            if len(paragraph) < 2:
                continue
                
            for i in range(len(paragraph) - 1):
                sentence_a = paragraph[i]
                sentence_b = paragraph[i + 1]
                is_next = True
                
                examples.append({
                    'sentence_a': sentence_a,
                    'sentence_b': sentence_b,
                    'is_next': is_next
                })
                
                # Add negative example (random sentence pair)
                if random.random() < 0.5:
                    random_para = random.choice(self.paragraphs)
                    if len(random_para) > 0:
                        random_sentence = random.choice(random_para)
                        examples.append({
                            'sentence_a': sentence_a,
                            'sentence_b': random_sentence,
                            'is_next': False
                        })
        
        print(f"Created {len(examples)} training examples")
        return examples
    
    def _create_mlm_mask(self, input_ids):
        labels = input_ids.clone()
        masked_input_ids = input_ids.clone()
        
        # Create candidate positions (exclude special tokens)
        special_tokens = [self.tokenizer.cls_token, self.tokenizer.sep_token, self.tokenizer.pad_token]
        candidate_positions = []
        
        for i, token_id in enumerate(input_ids):
            if token_id not in special_tokens and token_id != 0:  # 0 is padding
                candidate_positions.append(i)
        
        if not candidate_positions:
            return masked_input_ids, labels
        
        # Randomly mask tokens
        num_to_mask = max(1, int(len(candidate_positions) * self.mlm_probability))
        masked_positions = random.sample(candidate_positions, min(num_to_mask, len(candidate_positions)))
        
        for pos in masked_positions:
            # 80%: replace with [MASK]
            if random.random() < 0.8:
                masked_input_ids[pos] = self.tokenizer.mask_token
            # 10%: replace with random token
            elif random.random() < 0.5:
                masked_input_ids[pos] = random.randint(104, self.tokenizer.vocab_size - 1)
            # 10%: keep original (labels will still have the original)
        
        return masked_input_ids, labels
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Encode sentences
        encoding_a = self.tokenizer.encode(example['sentence_a'], max_length=self.max_length//2, truncation=True)
        encoding_b = self.tokenizer.encode(example['sentence_b'], max_length=self.max_length//2, truncation=True)
        
        # Combine sentences
        input_ids = torch.cat([
            encoding_a['input_ids'][0, :-1],  # Remove SEP from first
            encoding_b['input_ids'][0, 1:]    # Remove CLS from second, keep SEP
        ])
        
        attention_mask = torch.cat([
            encoding_a['attention_mask'][0, :-1],
            encoding_b['attention_mask'][0, 1:]
        ])
        
        token_type_ids = torch.cat([
            torch.zeros_like(encoding_a['token_type_ids'][0, :-1]),
            torch.ones_like(encoding_b['token_type_ids'][0, 1:])
        ])
        
        # Apply MLM
        masked_input_ids, mlm_labels = self._create_mlm_mask(input_ids)
        
        # Ensure proper length
        if len(masked_input_ids) > self.max_length:
            masked_input_ids = masked_input_ids[:self.max_length]
            attention_mask = attention_mask[:self.max_length]
            token_type_ids = token_type_ids[:self.max_length]
            mlm_labels = mlm_labels[:self.max_length]
        
        # NSP label
        nsp_label = torch.tensor(1 if example['is_next'] else 0, dtype=torch.long)
        
        return {
            'input_ids': masked_input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
            'mlm_labels': mlm_labels,
            'nsp_labels': nsp_label
        }

def collate_fn(batch):
    """Custom collate function to handle variable length sequences"""
    max_len = max(len(item['input_ids']) for item in batch)
    
    batched = {
        'input_ids': [],
        'attention_mask': [],
        'token_type_ids': [],
        'mlm_labels': [],
        'nsp_labels': []
    }
    
    for item in batch:
        seq_len = len(item['input_ids'])
        pad_len = max_len - seq_len
        
        batched['input_ids'].append(
            torch.cat([item['input_ids'], torch.zeros(pad_len, dtype=torch.long)])
        )
        batched['attention_mask'].append(
            torch.cat([item['attention_mask'], torch.zeros(pad_len, dtype=torch.long)])
        )
        batched['token_type_ids'].append(
            torch.cat([item['token_type_ids'], torch.zeros(pad_len, dtype=torch.long)])
        )
        batched['mlm_labels'].append(
            torch.cat([item['mlm_labels'], torch.zeros(pad_len, dtype=torch.long)])
        )
        batched['nsp_labels'].append(item['nsp_labels'])
    
    for key in batched:
        if key != 'nsp_labels':
            batched[key] = torch.stack(batched[key])
        else:
            batched[key] = torch.stack(batched[key])
    
    return batched

# Training function
def train_bert_pretraining(model, train_loader, num_epochs=3, learning_rate=5e-5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    mlm_criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    nsp_criterion = nn.CrossEntropyLoss()
    
    model.train()
    
    for epoch in range(num_epochs):
        total_mlm_loss = 0
        total_nsp_loss = 0
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            mlm_labels = batch['mlm_labels'].to(device)
            nsp_labels = batch['nsp_labels'].to(device)
            
            optimizer.zero_grad()
            
            mlm_scores, nsp_scores = model(input_ids, attention_mask, token_type_ids)
            
            # MLM loss
            mlm_loss = mlm_criterion(
                mlm_scores.view(-1, config.vocab_size), 
                mlm_labels.view(-1)
            )
            
            # NSP loss
            nsp_loss = nsp_criterion(nsp_scores, nsp_labels)
            
            loss = mlm_loss + nsp_loss
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_mlm_loss += mlm_loss.item()
            total_nsp_loss += nsp_loss.item()
            total_loss += loss.item()
            
            progress_bar.set_postfix({
                'MLM Loss': f'{mlm_loss.item():.4f}',
                'NSP Loss': f'{nsp_loss.item():.4f}',
                'Total Loss': f'{loss.item():.4f}'
            })
        
        avg_mlm_loss = total_mlm_loss / len(train_loader)
        avg_nsp_loss = total_nsp_loss / len(train_loader)
        avg_total_loss = total_loss / len(train_loader)
        
        print(f'Epoch {epoch+1} Completed:')
        print(f'  Average MLM Loss: {avg_mlm_loss:.4f}')
        print(f'  Average NSP Loss: {avg_nsp_loss:.4f}')
        print(f'  Average Total Loss: {avg_total_loss:.4f}')
        print('-' * 50)
    
    return model

def main():
    # Load dataset
    print("Loading WikiText-2 dataset...")
    data_dir = download_wikitext2()
    paragraphs = read_wiki(data_dir)
    
    # Initialize model and tokenizer
    tokenizer = WikiTextTokenizer()
    model = BertForPreTraining(config)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create dataset - use smaller subset for demo
    dataset_size = min(500, len(paragraphs))  # Use up to 500 paragraphs
    dataset = BertPretrainingDataset(paragraphs[:dataset_size], tokenizer, max_length=64)
    
    # Create dataloader with custom collate function
    dataloader = DataLoader(
        dataset, 
        batch_size=16, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=0  # Set to 0 to avoid multiprocessing issues
    )
    
    print(f"Training on {len(dataset)} examples with batch size 4")
    
    # Train
    print("Starting BERT pretraining...")
    model = train_bert_pretraining(
        model, dataloader, num_epochs=3, learning_rate=5e-5
    )
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config
    }, 'bert_pretrained.pth')
    
    print("Training completed! Model saved as 'bert_pretrained.pth'")
    return model, tokenizer

if __name__ == "__main__":
    model, tokenizer = main()