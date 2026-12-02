# 0013 · Doc3D downloader

Status: accepted · Logs: [01](../LOGS.md), [20](../LOGS.md) · Code: `download_doc3d.py`

## Decision
- Downloads from the Hugging Face dataset `StonyBrook-CVLab/doc3D-dataset`. The token is read from the `HF_ACCESS_TOKEN` environment variable; the script exits if it is not set.
- Modalities are selectable: `img`, `bm`, `wc`, `uv`, `alb`, `dmap`. The four DocScanner uses (`img`, `bm`, `wc`, `uv`) are marked.
- A chunk is chosen by number, as an inclusive range such as `1-5`, or as `all`. The script checks the archive list for the selected modalities and asks again when a chunk or range is unavailable.
- Files are extracted under `data/<modality>/<chunk>`.
