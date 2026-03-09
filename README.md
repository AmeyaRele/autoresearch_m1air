# autoresearch-m1-air

Autonomous research loop for character-level language model training on Apple Silicon, designed for constrained local hardware.

This project is inspired by Andrej Karpathy's autoresearch-style workflow and adapts the idea for a **MacBook M1 Air** using **PyTorch MPS** and a **local Ollama model**, instead of a dedicated CUDA GPU setup.

## Why this exists

Most autoresearch examples assume stronger GPU infrastructure. This repository focuses on:

- local-first iteration on Apple Silicon (`mps`)
- strict time-boxed experiments
- resilient handling for MPS-specific instability (for example, NaN divergence)
- code mutation + rollback when a new hypothesis underperforms

## Repository layout

```
.
├── autoresearch_m1.py   # Main orchestration loop (generate, run, score, accept/reject)
├── program.md           # System directive for architecture proposals
├── prepare.py           # Data loading and evaluation harness (val_bpb)
├── train.py             # Mutable model/training implementation
└── requirements.txt
```

## Requirements

- Python 3.8+
- macOS on Apple Silicon (M1/M2/M3/M4 recommended)
- PyTorch with MPS support
- [Ollama](https://ollama.com/) running locally
- OpenAI Python SDK (used against local Ollama OpenAI-compatible endpoint)

## Quickstart

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start Ollama and pull the model used by default in this repo:

```bash
ollama pull qwen2.5-coder:7b
```

4. Run the autoresearch loop:

```bash
python autoresearch_m1.py
```

## How it works

1. `program.md` defines constraints and optimization objective (`val_bpb`).
2. `autoresearch_m1.py` asks the local model for a new `train.py`.
3. The candidate `train.py` is executed under a fixed compute budget.
4. If score improves, keep it; otherwise revert from backup.
5. Repeat for up to `MAX_ITERATIONS`.

## Notes for M1 Air

- Uses `torch.device("mps")` when available.
- Avoids unsupported/unstable paths (`torch.compile`, fragile attention paths under dynamic autocast).
- Includes clipping and conservative defaults tuned for memory-constrained machines.

## Acknowledgments

- Conceptual inspiration: Andrej Karpathy's autoresearch direction and local-first experimentation ethos.
- This implementation is a practical adaptation for Apple Silicon laptops, especially MacBook M1 Air.

## License

MIT. See [LICENSE](LICENSE).
