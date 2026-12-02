# 0014 · Doc3D browser visualizer

Status: accepted · Logs: [22](../LOGS.md) · Code: `visualizer.py`, `visualizer/`

## Decision
- The visualizer was made with Claude. The interface is kept as provided.
- It is wired to this repo: the JSON settings, the dataset readers, the model classes and `runs/{seg,rec}/best.pth` as default checkpoints.
- It browses images and their BM, UV and WC maps, shows the configured train/validation split, runs Seg and Rec, and accepts an image from disk or a public URL.
- It serves locally (`127.0.0.1:8000` by default).
