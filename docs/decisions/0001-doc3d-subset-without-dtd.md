# 0001 · Doc3D subset without DTD

Status: accepted · Logs: [01](../LOGS.md)

## Context
The paper describes Doc3D as a 100k-image dataset. The full dataset does not fit the available local storage.

## Decision
- Train on chunk 1 of Doc3D (`img`, `bm`, `wc`, `uv`): 4,999 samples under `data/<modality>/1`.
- No DTD background replacement. Seg sees Doc3D's own backgrounds.
- No DTD replacement probability is chosen. The paper only says backgrounds are replaced randomly.

## Consequences
- Seg may not generalize well to cluttered real photos.
- Results are not directly comparable with the paper's numbers.
- A later full run on an external machine can add DTD. The probability would have to be picked then.
