# Logs

Chronological notes, kept as they were written. Decisions changed over time, so entries can disagree with each other. The current decisions are in [decisions/](decisions/), one per file, final choice only.

### 01 · `data: one chunk of Doc3D, no DTD`

| | Notes |
|---|---|
| did | Wrote a small script to download Doc3D from Hugging Face. It gets chunk 1's `img`, `bm`, `wc` and `uv` archives and extracts their files under `data/<modality>/1`. The local subset has 4,999 samples. The paper describes Doc3D as a 100k-image dataset; the full dataset does not fit the available local storage. The script reads `HF_ACCESS_TOKEN` from the environment or this repo's `.env` file. |
| decided | Skip DTD background replacement initially for the same storage reason. Segmentation will see Doc3D's own backgrounds, so it may not generalize well to cluttered real photos. A later full training run on an external machine can use DTD. |
| question | If DTD is added later, what replacement probability should be used? The paper only says backgrounds are replaced randomly. |
| note | Planned local training uses a roughly 5k-image subset, so its results are not directly comparable with the paper's numbers. |

### 02 · `dataset: Doc3D loader (dataset.py)`

| | Notes |
|---|---|
| did | Added a `Doc3D` loader for segmentation and rectification. Both modes return an image and paper mask; rectification also returns backward and forward maps. |
| decided | Use `wc` for masks (`bm` for the backward map and `uv` for the forward map); the paper does not specify the mask source. UV is zero off the paper, so fill those locations from the nearest paper coordinates before resizing. |
| decided | Apply HSV jitter to rectification samples to help with real-photo lighting and page-color variation. The paper gives no range, so use hue $\pm20^\circ$ and saturation/value $\pm20\%$. |
| decided | Use a seeded 2% validation split (seed 0). Both modes share it because BM coverage is complete. |

### 03 · `viz: look at the data (01_explore_data.ipynb)`

| | Notes |
|---|---|
| did | Added a notebook to view an image, backward-map channels, the `wc` mask, and an unwarp with ground-truth BM. It also checks map range and paper area over 200 random samples. |
| saw | The masks line up with the page, and the ground-truth unwarp looks flat. Raw BM values in the recorded 200-sample subset range from 14.7 to 434.5. |
| did | Ran the notebook on all 4,999 available samples (rec, no augmentation). All samples had corresponding image, BM, and WC data. A 200-sample check (NumPy seed 0) gave a BM range of 14.7–434.5. |

### 04 · `model: released DocScanner-L and U2NetP`

| | Notes |
|---|---|
| reference | The paper gives detailed architecture for DocScanner-B. The released model is DocScanner-L, so use its configuration as the local reference; the paper does not give full T/L configurations. |
| decided | Follow the released rectification model: 1/8-resolution flow state, warp the full encoder feature map, and give the update module displacement from identity. |
| did | Added the configurable DocScanner-L rectifier and U2NetP localizer. |

### 05 · `infer: load pretrained weights and rectify one image`

| | Notes |
|---|---|
| weights | The [official DocScanner README](https://github.com/fh2019ustc/DocScanner/) links to the [pretrained weights on Google Drive](https://drive.google.com/drive/folders/1W1_DJU8dfEh6FqDYqFQ7ypR38Z8c5r4D). |
| did | Added `inference.py` with three required flags: `--seg`, `--rec` and `--image`. It reads `seg.json` and `rec.json`, then saves `<image>_rec.png` under `rectified/`. |
| decided | Keep downloaded checkpoint files out of Git and leave inference outputs under `rectified/` trackable. |
| mistake | I did not plan for checkpoint-key compatibility when defining the models in 04. Loading the downloaded weights required changing the existing `Res`/`Enc`, `Rec`, `RFG`/`GRU`, and `CBR`/`RSU`/`RSUF`/`U2NetP` class and `forward` definitions in `encoder.py`, `rec.py`, `update.py` and `seg.py`. I should have planned this with the models. |
| names | Rec now follows the checkpoint hierarchy `fnet` (`conv1`, `layer1`–`layer3`, `conv2`) and `update_block` (`encoder` with `convc1`, `convc2`, `convf1`, `convf2`, `conv`; `gru` with `convz1`–`convq2`; `flow_head`; `mask`). U2NetP uses `stage1`–`stage6`, `stage5d`–`stage1d`, `rebnconv*`, `side1`–`side6` and `outconv`. |
| checked | Both checkpoints loaded strictly on CPU. The CLI saved `rectified/2_661_2-pr_Page_011-YU20001_rec.png` (448 × 448) from a downloaded image. |

### 06 · `viz: inspect pretrained inference`

| | Notes |
|---|---|
| did | Added `notebooks/02_visualize_pretrained_inference.ipynb` with hardcoded paths for `pretrained_weights/DocScanner-L.pth` and `pretrained_weights/seg.pth`, and the DocScanner-L architecture. It shows the input, mask, masked input and rectified output for four seed-0 images from `data/img/`. |
| note | The notebook locates the project root when run with `notebooks/` as the working directory, so its local imports and hardcoded data/weight paths resolve. |
| checked | Executed the notebook with the project kernel on CPU; all four sample rows rendered. |
| planned | Compare the pretrained mask with the dataset mask on the same images, then inspect how each affects rectification. |

### 07 · `loss: add segmentation and rectification losses`

| | Notes |
|---|---|
| did | Added BCE for the fused segmentation mask and six side outputs, plus the weighted multi-iteration Rec objective with L1 and line-consistency terms. |
| decided | Use mean L1 over both flow channels and all pixels. Compute line consistency by sampling the forward map at predicted backward-map coordinates, then averaging population variances along rows and columns. The paper does not specify these reductions or the sampling padding; use border padding. |
| decided | Use the paper's $\lambda=0.85$ and $\alpha=0.5$ for the 12 Rec predictions. |
| checked | On CPU with `split="all"`, `augment=False`, seed 0, and indices 0–3, mean `L_line(GT)=0.084728 px²`, `L_line(identity)=906.532 px²`, and `L1(identity, GT)=32.020 px`. The line-loss gradient was finite (norm 0.84162 for index 0). |
| checked | On index 0 (`2_470_3-pr_Page_389-Gnl0001.png`) with the downloaded weights and no optimizer step, Seg produced 7 outputs (BCE 7.23495); Rec produced 12 flows (total loss 33.92387, final L1 1.64682 px, line loss 3.34054 px²). Backpropagation through each objective gave finite parameter gradients. |

### 08 · `viz: compare pretrained and dataset masks`

| | Notes |
|---|---|
| reran | Compared the two segmentation masks on the four seed-0 notebook images and five additional inference images. Both pretrained models ran in eval mode on CPU; the dataset used `split="all"`, `augment=False`, and seed 0. Inputs were 288 × 288 and Rec used 12 updates. The predicted mask was thresholded at `tau=0.5`; the alternative was the corresponding `wc` mask from the dataset loader. |
| samples | `2_661_2-pr_Page_011-YU20001`, `2_808_5-pp_Page_372-xQG0001`, `1_200_4-tc_Page_382-mcw0001`, `2_128_3-pp_Page_328-Dmp0001`, `1_509_6-pp_Page_285-iaT0001`, `1_141_6-pr_Page_359-x4i0001`, `2_194_2-tc_Page_356-gRy0001`, `264_7-pp_Page_002-neK0001`, `1_949_4-pr_Page_393-1te0001`. |
| saw | Mean mask IoU against `wc` was 0.89276; two of nine samples were below 0.70 (0.6540 and 0.6205). The pretrained mask missed substantial page regions in some examples. |
| checked | With the same Rec weights, mean flow L1 against BM was 7.93554 px using predicted masks and 6.83814 px using `wc` masks. Mean line loss was 32.85614 px² and 25.45896 px², respectively. The `wc` mask lowered flow L1 on 4/9 samples and line loss on 5/9, so its benefit varied by image. |
| did | Added `notebooks/03_compare_pretrained_and_dataset_masks.ipynb` with mask overlays, both rectified outputs and per-image metrics for the nine samples. |
| uses | Notebook 03 imports `line_loss` from `loss.py` for the line-consistency metric; it measures BM flow L1 directly from each final Rec flow. |
| did | Ran `inference.py` on the five additional samples and saved their rectifications under `rectified/`. |
| did | Saved `ref_imgs/segmentation_mask_comparison.png` to compare the input, predicted-mask rectification and `wc`-mask rectification for all nine samples. |
| conclusion | The pretrained localizer gives poor masks on some of these examples, and using `wc` improved the mean rectification metrics. It did not improve every sample, so this check does not establish that the pretrained model is unusable or that `wc` is a universal replacement. |

### 09 · `fix: convert Doc3D maps from 1-based coordinates`

| | Notes |
|---|---|
| saw | The ground-truth unwarp already shown in notebook 01 had a small visual offset, so I inspected Doc3D's renderer implementation. |
| found | Doc3D's renderer uses 1-based coordinates, scales `uv` by 448, and counts `v` from the bottom. Treating the maps as 0-based with scale 447 caused the roughly 2.3 px round-trip error. |
| changed | Convert `bm` and `uv` maps to the loader's 288-pixel coordinate frame using the renderer's indexing convention. |
| reran | Fresh CPU comparison of the committed loader before this fix and the corrected loader, with seed 0, `rec/train`, augmentation off, size 288, and the first four samples (`2_470_3-pr_Page_389-Gnl0001`, `54_4-pr_Page_196-chF0001`, `1_365_4-pr_Page_215-7Ic0001`, `2_550_2-pp_Page_615-82h0001`). With the loader's current resize and nearest-fill behavior, before→after was: round-trip median/p95 1.908397/2.356925→0.001697/0.012063 px; `L_line(GT)` 0.084728/0.062317 px²; `L_line(identity)` 906.532/910.593 px²; `L1(identity, GT)` 32.020069/32.013645 px. |

### 10 · `train: record unresolved Rec training details`

| | Notes |
|---|---|
| open | The paper and released inference code do not specify the Rec optimizer details, weight decay, gradient clipping, the warm-up starting rate, or the learning-rate schedule after its peak. |
| known | The paper describes a 560,000-iteration run with a 27,000-step warm-up. The local subset calls for a shorter run, but the missing optimizer and schedule choices still need to be settled. |
| status | The training settings remain open at this stage; no training code or configuration has been added. |

### 11 · `train: add loops after Claude review of training choices`

| | Notes |
|---|---|
| consulted | Asked Claude to review the open Rec training details against the paper and released code. It pointed out RAFT-like elements in the recurrent flow updates, motion features, separable ConvGRU, convex upsampling, and detached flow state. This is an architectural analogy, not evidence of shared provenance. |
| decided | Compared RAFT training settings as a source of ideas for the local Rec trainer. It uses AdamW (epsilon 1e-8), weight decay 1e-5, global gradient-norm clipping at 1.0, and a linear `OneCycleLR`. These are local choices, not settings established by DocScanner's paper or inference code. |
| configured | Rec uses a local 2,000-step run, 50 warm-up steps, peak learning rate 1e-4, batch size 12, validation every 100 steps, lambda 0.85, and alpha 0.5. The schedule starts at 4e-6, reaches 1e-4 at step 50, and falls to 4e-10 at step 2,000. Seg uses Adam at 1e-4 for 45 epochs and decays after epoch 30. Both models start from random initialization and use the seeded 2% validation split. |
| did | Added `train.py` with separate Seg and Rec loops (`python train.py seg` or `python train.py rec`). It logs metrics to CSV and saves the best validation checkpoint. A non-empty output directory is left untouched; use a fresh `train.out` for another run. |
| checked | Fresh CPU smoke runs used the four samples listed in 09, a 25% validation split, batch size 2, and no workers. Seg ran one epoch (train loss 4.793770, validation IoU 0.0000); Rec ran four steps with two warm-up steps (final train loss 1147.591, L1 32.526 px, line loss 320.482 px²; validation losses 1119.241 at step 2 and 1133.142 at step 4). Both checkpoints loaded strictly through `inference.py`. These tiny runs check the loops and checkpoint format, not model quality. |

### 12 · `env: use Python 3.12 and PyTorch ROCm 7.2`

| | Notes |
|---|---|
| did | Added `.python-version` and pinned `torch==2.11.0+rocm7.2` in `requirements.txt`. Created the ignored `.venv` with `uv` and installed the project requirements. |
| checked | Python 3.12.16, PyTorch 2.11.0+rocm7.2, and HIP 7.2.26015 are installed; dependency checks and the earlier Seg/Rec CPU forward and backward smoke checks passed. |
| checked | With `HSA_OVERRIDE_GFX_VERSION=11.0.0` (as in [this Radeon 780M ROCm report on Reddit](https://www.reddit.com/r/frigate_nvr/comments/1i4hs4w)), one batch-1 Seg and Rec optimizer step on a Doc3D sample completed. The inference pipeline also completed with finite outputs. |
| hypothesis | The weaker predictions on examples 4 and 8 may be related to their tighter document framing. Rec predicts a dense coordinate mapping for the pixels, and a zoomed-in view may provide less surrounding page context for estimating that mapping. This explanation has not been tested. |
| decided | Run GPU processes for the Radeon 780M with `HSA_OVERRIDE_GFX_VERSION=11.0.0`. |

### 13 · `bench: compare CPU and ROCm performance`

| | Notes |
|---|---|
| did | Added `notebooks/04_benchmark_cpu_vs_rocm.ipynb` to time pretrained inference and Seg/Rec training updates on CPU and ROCm. |
| configured | Sets `HSA_OVERRIDE_GFX_VERSION=11.0.0` before importing PyTorch. Uses the downloaded pretrained weights, the first seed-0 inference image, and the first 25 training samples in order. Training uses batch size 1, one warm-up update, then 25 measured updates per model and device; CPU thread settings stay unchanged. Rec uses its configured 12 iterations. The notebook reports per-update timing, total time, throughput, and CPU/GPU speedup; it saves no checkpoints or benchmark files. |
| ran | I ran the benchmark with PyTorch 2.11.0+rocm7.2, 8 CPU threads, and the AMD Radeon 780M. Inference median CPU/GPU time was 0.4772/0.2879 s (1.66×). Seg's 25-update segment took 12.761/5.407 s (2.36×); Rec's took 25.511/14.353 s (1.78×). Throughput was 1.96/4.62 Seg samples/s and 0.98/1.74 Rec samples/s (CPU/GPU). |
| observed | Losses decreased over the segment and were similar across devices: Seg CPU 5.018159→3.100976, GPU 5.018154→3.134279; Rec CPU 6458.459961→3607.383057, GPU 6458.460449→3634.629395. |

### 14 · `train: add configured-batch preflight`

| | Notes |
|---|---|
| did | Added a `--check` option to `train.py` that runs one real optimizer update at the batch size in the selected JSON config without writing checkpoints or training logs. |
| use | Run `.venv/bin/python train.py seg --check` and then the same command with `rec` to check each configured batch on the device in its JSON settings. |
| observed | Repeated AMD GPU checks were inconsistent: identical settings sometimes passed and sometimes failed with memory, MIOpen, or GPU-hang errors. |
| decided | Use CPU for local training and preflight. |
| did | Added `train.device` to both JSON files and used it in the Seg and Rec training loops and `--check`. Both local configs set it to `cpu`. |

### 15 · `train: separate ROCm checks for Seg and Rec`

| | Notes |
|---|---|
| clarified | The earlier Seg and Rec checks were bundled into one command, so the result did not isolate which model failed. I reran them separately with `HSA_OVERRIDE_GFX_VERSION=11.0.0`. |
| observed | Rec's configured batch check passed on ROCm (batch size 12, loss 1386.1742). The full Rec run is ongoing: its CSV had reached step 690 of 2,000 at the latest check. Intermittent MIOpen timing warnings have appeared, but the run has continued; successful completion is not yet confirmed. |
| observed | Seg's configured batch check failed in MIOpen with an invalid elapsed-time error and no suitable convolution algorithm (`miopenStatusUnknownError`). ROCm is currently usable for this Rec run, but not for Seg at its configured batch size. |

### 16 · `viz: inspect training results`

| | Notes |
|---|---|
| did | Added `notebooks/05_results.ipynb` with training curves and qualitative rectifications after Rec updates 1, 2, 4, 8, and 12. It reports mean flow L1 and line loss over four samples from the configured validation split. |
| uses | Loads the best Seg and Rec checkpoints from `runs/seg` and `runs/rec`. |

### 17 · `infer: process an image folder`

| | Notes |
|---|---|
| did | Extended `inference.py` so `--image` accepts one image or a folder. Folder inputs process PNG and JPEG files in sorted order and save each rectified image under `rectified/`; single-image usage is unchanged. |

### 18 · `train: resume from checkpoints`

| | Notes |
|---|---|
| did | Added `--resume` for Seg and Rec. An initial `last.pth` is written at startup and refreshed at each validation with model, optimizer, scheduler, and progress state; `best.pth` remains the best inference checkpoint. Checkpoint writes use a temporary file before replacement. |
| logs | Resumed segments write to separate `train_resume*.csv` files, keeping earlier training rows intact; notebook 05 plots all training CSV segments. |
| note | The active Rec run predates this change and has only a model-and-step checkpoint. It can resume the weights and scheduler position, but its optimizer state is unavailable and will restart. Data-loader state is not saved. |

### 19 · `add comments and docstrings`

| | Notes |
|---|---|
| did | Added detailed comments and docstrings across the downloader, dataset, model, loss, training, and inference code. |
| clarified | Downloader docs explain the four first-chunk archives, their output folders, and the required environment token. |
| clarified | Dataset notes describe the Doc3D files, backward/forward map directions, coordinate frames, and why UV values are filled before resizing. Model notes list the paper-versus-released implementation differences and the RSU, ConvGRU, and convex-upsample blocks. |
| clarified | Loss and training notes explain the objectives, local reductions and schedule choices, validation metrics, and how resume handles older model-only checkpoints. Inference notes describe the sampling path from the 288-pixel flow to the original image. |
| note | These are explanatory changes only; executable behavior is unchanged. |

### 20 · `data/train: downloader options and training interruption handling`

| | Notes |
|---|---|
| did | Updated the downloader to choose among `img`, `bm`, `wc`, `uv`, `alb`, and `dmap`; it marks `img`, `bm`, `wc`, and `uv` as the modalities used by DocScanner. A chunk can be selected by number, as an inclusive range such as `1-5`, or as `all` available chunks for the chosen modalities. |
| changed | The script checks the archive list for the selected modalities and asks again when a number or range is unavailable. Extracted files go under `data/<modality>/<chunk>`. |
| investigated | Repeated isolated three-update Seg runs on the Radeon 780M with ROCm 7.2, `HSA_OVERRIDE_GFX_VERSION=11.0.0`, 288×288 inputs, and no data-loader workers. Batch 1 passed; batch 4 passed once and failed twice; batches 5, 6, 7, 12, and 16 failed in MIOpen; batch 8 timed out during MIOpen setup. No attempt reported out-of-memory, and no reliable maximum batch size was established. Temporary test files were removed. |
| clarified | MIOpen's “No suitable algorithm” means it could not find or run a usable convolution algorithm for that configuration at that time; it does not by itself show that the Seg operation is unsupported. See [MIOpen convolution documentation](https://rocm.docs.amd.com/projects/MIOpen/en/latest/doxygen/html/group__convolutions.html). Use CPU for local Seg training. |
| added | Ctrl+C requests a graceful stop: Seg completes its current batch and validates the partial epoch; Rec completes its current iteration and validates. Both refresh `last.pth`, update `best.pth` only when validation improves, then exit. DataLoader workers ignore SIGINT while the trainer finishes. |

### 21 · `train: add local checkpoints and training logs`

| | Notes |
|---|---|
| included | Prepared the current `runs/seg/` and `runs/rec/` checkpoint and CSV files for inclusion; `.gitignore` now allows these files while leaving other run outputs ignored. |
| ran | Rec reached 2,000 steps; its best checkpoint is from step 1,970 (validation loss 77.590). I estimate the run took about 6h 23m. |
| ran | The CPU Seg run took about 3h 49m through an interruption after batch 143 of 154 in epoch 5. `train.csv` records that partial epoch (loss 0.197721, validation IoU 0.978873). Resuming with the old checkpoint advanced to epoch 6; `train_resume.csv` records its completed epoch (loss 0.172597, validation IoU 0.979447), and the current best/last checkpoints are at epoch 6. |
| found | The interrupted checkpoint stored the epoch but not its batch position, so resume treated epoch 5 as complete and skipped its remaining batches. The saved epoch-6 state cannot recover the overwritten epoch-5 weights or exact batch position. |
| fixed | Seg checkpoints now store the active epoch, number of completed batches, partial loss/count, batch size, training-set size, and epoch shuffle seed. Resume reconstructs the same batch order and skips completed batches. An interrupted partial epoch is validated and checkpointed without advancing the scheduler or being logged as a completed epoch. Older checkpoints have no batch position, so they are treated as epoch-boundary checkpoints even if they were saved mid-epoch. |

### 22 · `viz: add the Doc3D browser visualizer`

| | Notes |
|---|---|
| did | Made a Doc3D browser visualizer with Claude. It browses dataset images and their BM, UV, and WC maps, shows the configured train/validation split, runs Seg and Rec, and accepts an image from disk or a public URL. |
| connected | Wired it to this repo's JSON settings, dataset readers, model classes, and `runs/{seg,rec}/best.pth` checkpoints. The interface was kept as provided. |

### 23 · `infer: rotate inputs before rectification`

| | Notes |
|---|---|
| added | Added `--rotate` to `inference.py` for clockwise input rotation. It accepts 90, 180, or 270. The rotation is applied before inference for a single image or every image in a folder. Would be useful for eval. |
