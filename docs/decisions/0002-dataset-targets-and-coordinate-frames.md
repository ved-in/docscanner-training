# 0002 · Dataset targets and coordinate frames

Status: accepted · Logs: [02](../LOGS.md), [09](../LOGS.md) · Code: `dataset.py`

## Context
The paper does not say where the mask comes from. Doc3D's `uv` is zero off the paper, and its renderer uses its own indexing convention.

## Decision
- Mask `M` comes from `wc`: a pixel is paper if any coordinate channel is nonzero. It is resized to 288 and thresholded at 0.5.
- The backward map comes from `bm`. The forward map `g` comes from `uv`. Neither is derived by inverting the other.
- `uv` is zero off the paper, so it is filled from the nearest paper coordinate at 448 × 448 before resizing. Resizing first would blend zeros into the page edge and change the line loss.
- `bm` and `uv` follow the Doc3D renderer: 1-based coordinates, `uv` scaled by 448, `v` counted from the bottom. Both are converted to the loader's 288-pixel frame (scale `(288 - 1) / 447`).

## Consequences
- With this conversion the ground-truth round trip error on the four checked samples is a median of 0.0017 px (p95 0.0121 px).
- Changing the resize order, the fill or the indexing changes `L_line` and the ground-truth unwarp.
