# 0004 · Follow the released DocScanner-L

Status: accepted · Logs: [04](../LOGS.md) · Code: `model/`, `seg.json`, `rec.json`

## Context
The paper gives the architecture in detail for DocScanner-B only. The released model is DocScanner-L, and the paper does not give full T/L configurations.

## Decision
Use the released model as the reference, configured through the `model` sections of `rec.json` and `seg.json`:

- Rec: 1/8-resolution flow state; the full encoder output `[h0 | c0]` is warped before the hidden/context split; the update module receives displacement from identity; the total displacement is convex-upsampled at each iteration; the flow state is detached between iterations (`detach: true`); 12 iterations.
- Seg: U2-Net-P with the released stage layout; mask threshold `tau = 0.5`.

## Consequences
- This differs from the paper in several places. They are listed in the comments of `model/rec.py` and `model/update.py`.
