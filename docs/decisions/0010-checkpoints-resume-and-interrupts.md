# 0010 · Checkpoints, resume and interrupts

Status: accepted · Logs: [11](../LOGS.md), [18](../LOGS.md), [20](../LOGS.md), [21](../LOGS.md) · Code: `train.py`

## Decision
- `best.pth` is the best validation checkpoint and is what inference uses. `last.pth` is the resume checkpoint, written at startup and refreshed at each validation.
- `last.pth` holds the model, optimizer, scheduler and progress state. Writes go to a temporary file first and then replace the checkpoint.
- Seg checkpoints also store the active epoch, completed batches, partial loss and count, batch size, training-set size and the epoch shuffle seed. Resume rebuilds the same batch order and skips completed batches.
- Older checkpoints have no batch position, so Seg treats them as epoch-boundary checkpoints. Model-only checkpoints restart the optimizer and advance the scheduler to the saved step.
- `--resume` writes to `train_resume.csv` (then `train_resume_2.csv`, ...), so earlier rows are kept. Notebook 05 plots all segments.
- A non-empty `train.out` is refused unless resuming.
- Ctrl+C asks for a graceful stop. Seg finishes its current batch, Rec its current iteration. Then it validates, refreshes `last.pth`, updates `best.pth` only if validation improved, and exits. An interrupted partial Seg epoch is validated and checkpointed without advancing the scheduler or being logged as a completed epoch. DataLoader workers ignore SIGINT.

## Consequences
- Data-loader state is not saved.
- The `runs/seg` checkpoints are at epoch 6. They were reached by resuming from a checkpoint that had no batch position, so the rest of epoch 5 was skipped and cannot be recovered.
- `runs/rec` only has `best.pth` (no `last.pth`). Resuming from it restores the weights and the scheduler position, but the optimizer restarts.
