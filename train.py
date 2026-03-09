# Mutable Genome - Training Loop
import torch
import torch.nn as nn
from prepare import get_batch, evaluate_val_bpb

VOCAB_SIZE = 65 # TinyShakespeare unique characters

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, 32)
        self.proj = nn.Linear(32, VOCAB_SIZE)
        
    def forward(self, x):
        return self.proj(self.emb(x))

def train():
    device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    model = SimpleModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    model.train()
    for step in range(100): # Short run to fit in the 5 min budget
        xb, yb = get_batch('train', batch_size=32, block_size=64)
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        
        B, T, C = logits.shape
        loss = nn.functional.cross_entropy(logits.view(B*T, C), yb.view(B*T))
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
    val_bpb = evaluate_val_bpb(model)
    print(f"val_bpb: {val_bpb:.4f}")

if __name__ == '__main__':
    train()