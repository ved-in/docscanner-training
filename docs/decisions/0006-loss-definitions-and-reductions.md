# 0006 · Loss definitions and reductions

Status: accepted · Logs: [07](../LOGS.md) · Code: `loss.py`

## Context
The paper does not specify the reductions or the sampling padding, and the released repo has no loss code.

## Decision
- Seg: pixel-mean BCE on the fused mask and the six side outputs, summed.
- Rec: sum over the 12 predictions of `lambda^(K-k) * (L1 + alpha * L_line)`, with `lambda = 0.85` and `alpha = 0.5` (from the paper).
- `L1` is the mean over both flow channels and all pixels.
- `L_line` samples the forward map `g` at the predicted backward-map coordinates (bilinear, border padding), takes the population variance (`unbiased=False`) along rows and columns, and averages. The unit is px².

## Consequences
- The L1 reduction keeps `alpha`'s scale comparable to the line term.
- Border padding, the population variance and the final means are local choices.
