# Immutable Environment (Data & Evaluation Harness)
# The agent is NOT allowed to modify this file.
import torch
import os
import requests
import math

# 1. Download TinyShakespeare
data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
data_path = 'input.txt'
if not os.path.exists(data_path):
    print("Downloading TinyShakespeare dataset...")
    with open(data_path, 'w', encoding='utf-8') as f:
        f.write(requests.get(data_url).text)

# 2. Character-level Tokenizer
with open(data_path, 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
VOCAB_SIZE = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]

# 3. Train/Val Split
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split='train', batch_size=32, block_size=64):
    data_split = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i:i+block_size] for i in ix])
    y = torch.stack([data_split[i+1:i+block_size+1] for i in ix])
    device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    return x.to(device), y.to(device)

@torch.no_grad()
def evaluate_val_bpb(model, eval_iters=10):
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        X, Y = get_batch('val')
        logits = model(X)
        B, T, C = logits.shape
        logits = logits.view(B*T, C)
        Y = Y.view(B*T)
        loss = torch.nn.functional.cross_entropy(logits, Y)
        losses[k] = loss.item()
    
    avg_loss = losses.mean().item()
    bpb = avg_loss / math.log(2) # Convert natural log loss to Bits Per Byte (Character)
    model.train()
    return bpb
