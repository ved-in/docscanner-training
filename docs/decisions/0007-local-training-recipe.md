# 0007 · Local training recipe

Status: accepted · Logs: [10](../LOGS.md), [11](../LOGS.md) · Code: `train.py`, `seg.json`, `rec.json`

## Context
The paper gives AdamW, warm-up, `lambda` and `alpha` for Rec, and a 560,000-iteration run with 27,000 warm-up steps. It does not give weight decay, gradient clipping, the warm-up starting rate or the schedule after the peak. The released repo has no trainer.

## Decision
Both models start from random initialization and use the seeded 2% validation split.

Rec (`rec.json`):
- AdamW (eps 1e-8, weight decay 1e-5), global gradient-norm clipping at 1.0, linear `OneCycleLR`. These follow RAFT's training settings.
- 2,000 steps, 50 warm-up steps, peak learning rate 1e-4, batch size 12.
- The rate starts at 4e-6, reaches 1e-4 at step 50 and ends at 4e-10 at step 2,000.
- Validation cadence is `train.val_every` (currently 10). The best checkpoint is picked by the full weighted loss over all flow predictions.

Seg (`seg.json`):
- Adam at 1e-4, batch size 32, 45 epochs, learning rate × 0.1 after epoch 30.
- The best checkpoint is picked by validation IoU.

## Consequences
- The local Rec run is far shorter than the paper's, so its results are not comparable.
- Weight decay, clipping and the schedule are local choices, not settings from DocScanner.
