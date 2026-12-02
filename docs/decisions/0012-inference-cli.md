# 0012 · Inference CLI

Status: accepted · Logs: [05](../LOGS.md), [17](../LOGS.md), [23](../LOGS.md) · Code: `inference.py`

## Decision
- `--seg`, `--rec` and `--image` are required. `--image` is one file or a folder (PNG and JPEG, sorted).
- `--rotate` (90, 180 or 270) rotates each input clockwise before inference.
- Architecture settings come from `seg.json` and `rec.json`.
- The pipeline follows the released one: 288 × 288 input, thresholded mask, masked input, 12 Rec iterations, grid scaling `(2 * (flow / 286.8) - 1) * 0.99`, resize to the original size, 3 × 3 box blur, sample the original photo.
- Outputs are saved as `rectified/<image>_rec.png`. The device is CUDA when available, CPU otherwise.
