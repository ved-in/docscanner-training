# 0003 · Validation split and augmentation

Status: accepted · Logs: [02](../LOGS.md), [11](../LOGS.md) · Code: `dataset.py`

## Decision
- 2% validation split, shuffled with seed 0. Seg and Rec share it because `bm` coverage is complete.
- Inputs are resized to 288 × 288.
- Only the training set is augmented. Validation is never augmented.
- Augmentation is HSV jitter on Rec samples only: hue ±20°, saturation and value scaled by 0.8–1.2. Seg gets no augmentation.

## Consequences
- The paper mentions HSV jitter for Rec but gives no magnitudes. The ranges and the split are local choices.
