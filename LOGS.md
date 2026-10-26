### 01 · `data: one chunk of Doc3D, no DTD`

| | Notes |
|---|---|
| did | Wrote a small script to download Doc3D from Hugging Face. It gets chunk 1's `img`, `bm`, `wc` and `uv` archives and extracts their files under `data/<modality>/1`. The local subset has 4,999 samples. The paper describes Doc3D as a 100k-image dataset; the full dataset does not fit the available local storage. The script reads `HF_ACCESS_TOKEN` from the environment or this repo's `.env` file. |
| decided | Skip DTD background replacement initially for the same storage reason. Segmentation will see Doc3D's own backgrounds, so it may not generalize well to cluttered real photos. A later full training run on an external machine can use DTD. |
| question | If DTD is added later, what replacement probability should be used? The paper only says backgrounds are replaced randomly. |
| note | Planned local training uses a roughly 5k-image subset, so its results are not directly comparable with the paper's numbers. |
