# 0005 · Checkpoint-compatible module names

Status: accepted · Logs: [05](../LOGS.md) · Code: `model/`, `inference.py`

## Context
The released checkpoints have to load into the local models with strict key matching.

## Decision
Module and parameter names follow the released checkpoint hierarchy:

- Rec: `fnet` (`conv1`, `layer1`–`layer3`, `conv2`) and `update_block` (`encoder` with `convc1`, `convc2`, `convf1`, `convf2`, `conv`; `gru` with `convz1`–`convq2`; `flow_head`; `mask`).
- U2NetP: `stage1`–`stage6`, `stage5d`–`stage1d`, `rebnconv*`, `side1`–`side6`, `outconv`.

## Consequences
- Both released checkpoints load strictly. Checkpoint compatibility has to be kept in mind for any model class or `forward` change.
- `inference.py` accepts raw state dicts, `{"model": ...}` checkpoints from `train.py`, and keys with a `model.` prefix.
