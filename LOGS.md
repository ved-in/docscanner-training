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
