# 0008 · Python 3.12 and PyTorch ROCm 7.2

Status: accepted · Logs: [12](../LOGS.md)

## Decision
- Python 3.12 (`.python-version`).
- `torch==2.11.0+rocm7.2`, pinned in `requirements.txt` with the PyTorch ROCm package index.
- The virtual environment is `.venv`, created with `uv` and ignored by Git.

## Consequences
- The pinned wheel targets AMD GPUs. Other hardware needs a different `torch` line.
