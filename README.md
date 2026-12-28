# docscanner-training

[DocScanner](https://github.com/fh2019ustc/DocScanner/) straightens curved lines of text in photos of bent or crumpled pages. The authors released the weights and inference code. This repo adds a PyTorch training pipeline reconstructed from the [paper](https://arxiv.org/abs/2110.14968) and that code.

[DocScanner, Unwarped](https://ved-in.github.io/writings/docscanner-training/) covers the full project. See the [progress log](docs/LOGS.md) for what changed along the way and [docs/decisions/](docs/decisions/) for the current training setup.

The [included checkpoints and logs](runs/) come from a small run on the first chunk of Doc3D (4,999 samples). The rectifier finished 2,000 steps. Segmentation training stopped early, with the latest checkpoint at epoch 6. Neither checkpoint has been benchmarked. This run doesn't reproduce the paper's results.

## Inference

Use Python 3.12 and `uv`. The PyTorch wheel in [requirements.txt](requirements.txt) is for ROCm 7.2. For CPU or NVIDIA, change the `torch` line and ROCm index before installing.

Run these from the repo root in Bash.

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

For inference on your own photos, download the [authors' weights](https://drive.google.com/drive/folders/1W1_DJU8dfEh6FqDYqFQ7ypR38Z8c5r4D). Put both files in `pretrained_weights/` and replace `photo.jpg` with your image.

```bash
python inference.py --seg pretrained_weights/seg.pth --rec pretrained_weights/DocScanner-L.pth --image photo.jpg
```

To use the checkpoints bundled with this repo, run

```bash
python inference.py --seg runs/seg/best.pth --rec runs/rec/best.pth --image photo.jpg
```

Both commands write to `rectified/photo_rec.png`, so move the first output if you're comparing them. `--image` also takes a folder of PNGs and JPEGs. For sideways photos, `--rotate` takes 90, 180 or 270 degrees clockwise.

## Training

Set `HF_ACCESS_TOKEN` in your shell to a Hugging Face token with access to Doc3D.

```bash
python download_doc3d.py
```

Enter `1,2,3,4` for the modalities (`img`, `bm`, `wc`, `uv`) and then `1` for the chunk. The files end up in `data/<modality>/1/`. The included runs used the original backgrounds and held out 2% for validation.

Change `train.out` in [seg.json](seg.json) and [rec.json](rec.json) before starting a new run. Give each model its own empty directory. The defaults point to the included runs and the script will refuse to overwrite them.

The defaults match the hardware used for these runs. Segmentation ran on CPU and rectification on a Radeon 780M with `HSA_OVERRIDE_GFX_VERSION=11.0.0`. PyTorch uses `cuda` for ROCm too. For CPU-only training, set `train.device` to `cpu` in both configs.

```bash
python train.py seg
python train.py rec
```

You can run either one independently. The rectifier gets its page mask from Doc3D during training, so you don't have to train the segmenter first.

`--check` does one optimizer update without saving anything. `--resume` picks up from `last.pth` or, if that's missing, `best.pth`. The included [Rec checkpoint](runs/rec/) has no saved optimizer state, so the optimizer starts over if you resume from it.

To browse Doc3D maps and run the models on individual images, start the [visualizer](visualizer.py) with `python visualizer.py` and open `http://127.0.0.1:8000`.

## Doc3D coordinates

The original loader assumed zero-based coordinates and scaled UV by 447. That put a pixel about two pixels away from its starting point after a trip from the flat page to the photo and back. Doc3D uses one-based coordinates, scales UV by 448 and counts `v` from the bottom. The [corrected conversion](docs/decisions/0002-dataset-targets-and-coordinate-frames.md) brought the median error on four samples down to 0.0017 pixels.

## Zoom sensitivity

Compare the 1.6× and 1.7× crops of [photo 1_2](exp/zoom_sensitivity/comparisons/1_2.svg). Local distortion dropped from 27 to 12 in a single step. Similar drops happened at different zoom levels across photos.

The experiment used the released DocScanner-L weights on all 130 uncropped DocUNet originals. Each photo's tightest crop supplied the mask for all its zoom levels.

[exp/zoom_sensitivity/](exp/zoom_sensitivity/) contains the [scores](exp/zoom_sensitivity/logs.csv), plots and [comparisons for each photo](exp/zoom_sensitivity/comparisons/). Only the outputs are published. The experiment code isn't included.
