# Contributing

Thanks for your interest in improving this project.

## Development workflow

1. Create a feature branch from `main`.
2. Keep changes focused and small.
3. Run the training loop or a minimal reproduction to validate behavior.
4. Open a pull request with:
   - what changed
   - why it changed
   - how it was validated

## Scope guidance

- Keep this repo focused on Apple Silicon local experimentation.
- Prefer changes that improve robustness on MPS and memory-constrained devices.
- Avoid adding cloud/GPU-only assumptions without a clear fallback path.

## Coding expectations

- Python 3.8+ compatibility.
- Keep orchestration logic readable and explicit.
- Document non-obvious constraints (especially MPS-specific behavior).
