"""
Autonomous AI Research on Apple Silicon (M1/M2/M3/M4)
Implementation of the localized, agentic training loop.

Requires:
- Python 3.8+
- PyTorch (with MPS support)
- openai python package (`pip install openai`)
- Ollama running locally with the Qwen 2.5 Coder 14B model (`ollama run qwen2.5-coder:14b`)
"""

import os
import time
import subprocess
import re
import shutil
import sys # <-- ADD THIS IMPORT
from openai import OpenAI

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
# Pointing to local Ollama instance as described in the report
OLLAMA_BASE_URL = 'http://localhost:11434/v1/'
API_KEY = 'ollama' # Required by SDK, ignored by Ollama
MODEL_NAME = 'qwen2.5-coder:7b' # Safer model for M1 Air memory constraints

TIMEOUT_SECONDS = 300 # 5-minute fixed compute budget
MAX_ITERATIONS = 100
BEST_SCORE = float('inf')

# ==========================================
# INITIALIZATION OF TRIPARTITE CODEBASE
# ==========================================
def initialize_environment():
    """Creates the necessary files if they do not exist."""
    
    # 1. program.md (The Fitness Landscape / Context Engineering)
    if not os.path.exists("program.md"):
        with open("program.md", "w") as f:
            f.write("""# Autonomous Research Directive
You are an expert AI researcher optimizing a PyTorch language model on an Apple M1 GPU.

## Hardware Constraints (CRITICAL)
- Device: `mps` (Metal Performance Shaders).
- DO NOT use `torch.compile` (unsupported on MPS).
- DO NOT use FlashAttention or `torch.nn.functional.scaled_dot_product_attention` with dynamic autocast.
- Manage precision explicitly. Cast optimizer state buffers to FP32 to prevent NaN divergence.
- Use aggressive gradient clipping (`torch.nn.utils.clip_grad_norm_`) before the optimizer step.

## Objective
Minimize the `val_bpb` (Validation Bits Per Byte). 

## Output Format
Output ONLY valid, fully executable Python code for `train.py`. Do not include markdown formatting like \`\`\`python, just the raw code.
""")

    # 2. prepare.py (The Immutable Environment)
    if not os.path.exists("prepare.py"):
        with open("prepare.py", "w") as f:
            f.write("""# Immutable Environment (Data & Evaluation Harness)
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
""")

    # 3. train.py (The Mutable Genome)
    if not os.path.exists("train.py"):
        with open("train.py", "w") as f:
            f.write("""# Mutable Genome - Training Loop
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
""")

# ==========================================
# AGENTIC LOOP FUNCTIONS
# ==========================================
def run_training_experiment():
    """Executes train.py under a strict fixed compute budget."""
    print("🚀 Initiating 5-minute fixed-budget training run...")
    try:
        # USE sys.executable TO MATCH THE CURRENT PYTHON ENVIRONMENT
        result = subprocess.run(
            [sys.executable, 'train.py'], 
            capture_output=True, 
            text=True, 
            timeout=TIMEOUT_SECONDS
        )
        output = result.stdout + result.stderr
        
        # Check for MPS NaN Divergence Crisis
        if "NaN" in output or "nan" in output.lower():
            print("❌ Run failed: NaN divergence detected (MPS Instability).")
            return None, output
            
        # Parse for Information-Theoretic Evaluation: Validation Bits Per Byte
        match = re.search(r'val_bpb:\s*([0-9.]+)', output)
        if match:
            return float(match.group(1)), output
        else:
            print("❌ Run failed: val_bpb metric not found in output.")
            print("\n--- 🛑 SCRIPT ERROR LOG (Last 15 lines) ---")
            print('\n'.join(output.strip().split('\n')[-15:]))
            print("------------------------------------------\n")
            return None, output
            
    except subprocess.TimeoutExpired:
        print("⏳ Time budget exhausted (5 mins). Run terminated.")
        return None, "Timeout"

def hypothesize_new_architecture(client, program_text, current_train_text, last_score):
    """Generates the next iteration of train.py using the local cognitive engine."""
    
    # Implementing Context Engineering: Stateless Execution Loop
    # We only pass the current state and the last result to prevent context bleed.
    prompt = f"""
Current Best `val_bpb`: {last_score}

Here is the current `train.py` code:
```python
{current_train_text}
```

Based on your directives in `program.md`, provide the complete updated code for `train.py` to improve the `val_bpb`.
Do not output anything other than the python code.
"""

    print("🧠 Generating architectural hypothesis via local Ollama...")
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": program_text},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        # Safe context window for 8GB/16GB M1 Air to prevent out-of-memory crashes
        extra_body={
            "options": {
                "num_ctx": 4096 
            }
        }
    )
    
    new_code = response.choices[0].message.content
    
    # Robustly extract python code if the LLM includes markdown chatter
    if "```python" in new_code:
        new_code = new_code.split("```python")[1].split("```")[0]
    elif "```" in new_code:
        new_code = new_code.split("```")[1].split("```")[0]
        
    return new_code.strip()

# ==========================================
# MAIN ORCHESTRATOR
# ==========================================
def main():
    global BEST_SCORE
    initialize_environment()
    
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=API_KEY)
    
    with open("program.md", "r") as f:
        program_text = f.read()

    print(f"Starting Local Autoresearch Loop on M1.")
    print(f"Targeting Local Inference URL: {OLLAMA_BASE_URL}")
    print("-" * 50)
    
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n=== Iteration {iteration} ===")
        
        with open("train.py", "r") as f:
            current_train_text = f.read()
            
        # 1. Formulate Hypothesis
        new_train_text = hypothesize_new_architecture(
            client, 
            program_text, 
            current_train_text, 
            BEST_SCORE
        )
        
        # Backup current working genome
        shutil.copyfile("train.py", "train_backup.py")
        
        # Apply mutation
        with open("train.py", "w") as f:
            f.write(new_train_text)
            
        # 2. Execute Experiment
        score, logs = run_training_experiment()
        
        # 3. Evaluate and Hill-Climb
        if score is not None and score < BEST_SCORE:
            print(f"✅ Hypothesis SUCCESS! New Best val_bpb: {score:.4f} (Previous: {BEST_SCORE})")
            BEST_SCORE = score
            # Commit changes (backup is discarded)
        else:
            reason = f"Score {score} >= {BEST_SCORE}" if score is not None else "Run failed/diverged"
            print(f"⏪ Hypothesis REJECTED. Reverting code. Reason: {reason}")
            # Revert mutation
            shutil.copyfile("train_backup.py", "train.py")
            
        time.sleep(2) # Brief cooldown for MPS/Unified Memory clearance

if __name__ == "__main__":
    main()