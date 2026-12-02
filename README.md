# docscanner-training

Local reimplementation of [DocScanner](https://github.com/fh2019ustc/DocScanner/) (document image rectification, [arXiv 2110.14968](https://arxiv.org/abs/2110.14968)) plus the training code the official repo does not ship. Two modules, trained separately on a small subset of Doc3D:

- **Seg**: U2-Net-P document localizer (`model/seg.py`).
- **Rec**: DocScanner-L progressive rectifier (`model/rec.py`, `model/encoder.py`, `model/update.py`).

The paper and the released code do not specify everything needed to train, so a lot of settings here are local choices. They are written down in [docs/decisions](docs/decisions/), and the history of how I got there is in [docs/LOGS.md](docs/LOGS.md).

## Status

| | |
|---|---|
| data | 4,999 Doc3D samples (chunk 1), no DTD background replacement, 2% validation split. Results are not directly comparable with the paper's numbers. |
| Rec | Full 2,000-step run finished. Best checkpoint is from step 1,970 (validation loss 77.590). |
| Seg | Configured for 45 epochs, but the run was interrupted. The checkpoints in `runs/seg/` are from epoch 6 (validation IoU 0.9794), so it is unfinished. |
| not done | No benchmark evaluation is recorded in the logs yet. |

## Layout

```
download_doc3d.py   fetch Doc3D chunks from Hugging Face
dataset.py          Doc3D loader (seg and rec modes)
model/              U2NetP (Seg) and Rec (encoder, update block, geometry helpers)
loss.py             Seg BCE and Rec L1 + line-consistency losses
train.py            Seg and Rec training loops
inference.py        rectify one image or a folder
visualizer.py       local browser UI (static files in visualizer/)
seg.json rec.json   model, data and training settings
notebooks/          exploration, comparisons, benchmark, results
runs/               local checkpoints and training CSVs (seg, rec)
rectified/          inference outputs
ref_imgs/           saved comparison figures
```

## Setup

Python 3.12 (see `.python-version`).

```
uv venv
uv pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.11.0+rocm7.2` from the PyTorch ROCm index. On other hardware, change that line.

## Data

```
export HF_ACCESS_TOKEN=...
python download_doc3d.py
```

The script asks for the modalities (`img`, `bm`, `wc` and `uv` are the ones DocScanner uses) and for a chunk: one number, an inclusive range such as `1-5`, or `all`. Files are extracted under `data/<modality>/<chunk>`. `data/` is not tracked by Git.

## Pretrained weights

The official README links the weights on Google Drive. Put them under `pretrained_weights/` (not tracked); the notebooks expect `DocScanner-L.pth` and `seg.pth` there.

## Inference

```
python inference.py --seg pretrained_weights/seg.pth --rec pretrained_weights/DocScanner-L.pth --image photo.jpg
python inference.py --seg runs/seg/best.pth --rec runs/rec/best.pth --image photos/ --rotate 90
```

`--image` takes one image or a folder (PNG and JPEG, sorted). `--rotate` (90, 180 or 270) rotates each input clockwise before inference. Outputs are saved as `rectified/<name>_rec.png`. Architecture settings come from `seg.json` and `rec.json`.

## Training

```
python train.py seg
HSA_OVERRIDE_GFX_VERSION=11.0.0 python train.py rec
```

- Settings live in `seg.json` / `rec.json`. `train.device` is `cpu` for Seg and `cuda` (ROCm) for Rec.
- `--check` runs one real optimizer update at the configured batch size and device, without writing checkpoints or logs.
- `--resume` continues from `last.pth` (or `best.pth`) in `train.out`. Resumed segments log to `train_resume*.csv`.
- A non-empty `train.out` is refused unless you resume, so set a fresh `train.out` for a new run. The committed `runs/seg` and `runs/rec` already hold results.
- Ctrl+C stops gracefully: the current batch (Seg) or iteration (Rec) finishes, then it validates, saves and exits.
- `HSA_OVERRIDE_GFX_VERSION=11.0.0` is what I use for the Radeon 780M. Other GPUs may need something else.

## Visualizer

```
python visualizer.py
```

Opens a local server at `http://127.0.0.1:8000`. Browse Doc3D samples and their BM, UV and WC maps, see the train/validation split, run Seg and Rec, or load an image from disk or a public URL. Options: `--root`, `--seg`, `--rec`, `--host`, `--port`, `--cpu`.

## Notebooks

Run with `notebooks/` as the working directory.

| | |
|---|---|
| `01_explore_data` | images, BM channels, WC mask and ground-truth unwarp |
| `02_visualize_pretrained_inference` | input, mask, masked input and output for the released weights |
| `03_compare_pretrained_and_dataset_masks` | pretrained mask vs `wc` mask, and what each does to rectification |
| `04_benchmark_cpu_vs_rocm` | inference and training update timings on CPU and ROCm |
| `05_results` | training curves and qualitative rectifications from `runs/` |

## Docs

- [docs/LOGS.md](docs/LOGS.md): chronological logs. Decisions changed over time, so entries can disagree with each other.
- [docs/decisions](docs/decisions/): one file per decision, current choice only.

| | Decision |
|---|---|
| 0001 | [Doc3D subset without DTD](docs/decisions/0001-doc3d-subset-without-dtd.md) |
| 0002 | [Dataset targets and coordinate frames](docs/decisions/0002-dataset-targets-and-coordinate-frames.md) |
| 0003 | [Validation split and augmentation](docs/decisions/0003-validation-split-and-augmentation.md) |
| 0004 | [Follow the released DocScanner-L](docs/decisions/0004-follow-released-docscanner-l.md) |
| 0005 | [Checkpoint-compatible module names](docs/decisions/0005-checkpoint-compatible-module-names.md) |
| 0006 | [Loss definitions and reductions](docs/decisions/0006-loss-definitions-and-reductions.md) |
| 0007 | [Local training recipe](docs/decisions/0007-local-training-recipe.md) |
| 0008 | [Python 3.12 and PyTorch ROCm 7.2](docs/decisions/0008-python-3-12-and-pytorch-rocm.md) |
| 0009 | [Training devices](docs/decisions/0009-training-devices.md) |
| 0010 | [Checkpoints, resume and interrupts](docs/decisions/0010-checkpoints-resume-and-interrupts.md) |
| 0011 | [Files tracked by Git](docs/decisions/0011-git-tracked-files.md) |
| 0012 | [Inference CLI](docs/decisions/0012-inference-cli.md) |
| 0013 | [Doc3D downloader](docs/decisions/0013-doc3d-downloader.md) |
| 0014 | [Doc3D browser visualizer](docs/decisions/0014-doc3d-browser-visualizer.md) |
