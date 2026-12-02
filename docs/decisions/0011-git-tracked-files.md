# 0011 · Files tracked by Git

Status: accepted · Logs: [05](../LOGS.md), [21](../LOGS.md) · Code: `.gitignore`

## Decision
- Not tracked: downloaded data (`data/`), downloaded pretrained weights (`pretrained_weights/`), `.env` files, `.venv`, and interrupted-write leftovers (`*.tmp`, `*.part`). Both folders keep a `.gitkeep`.
- Tracked: inference outputs under `rectified/`, and the local checkpoints and training CSVs under `runs/seg/` and `runs/rec/`.

## Consequences
- `runs/` has no ignore rule. A new run in a fresh `train.out` shows up in Git unless a rule is added.
