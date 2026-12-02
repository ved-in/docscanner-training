# 0009 · Training devices

Status: accepted · Logs: [12](../LOGS.md), [14](../LOGS.md), [15](../LOGS.md), [20](../LOGS.md) · Code: `train.py`, `seg.json`, `rec.json`

## Context
The local GPU is a Radeon 780M on ROCm 7.2. Seg's configured batch fails in MIOpen on it. In isolated three-update runs batch 1 passed, batch 4 passed once and failed twice, batches 5, 6, 7, 12 and 16 failed and batch 8 timed out during MIOpen setup. No run reported out-of-memory and no reliable maximum batch size was found. Rec's configured batch (12) passes on ROCm.

## Decision
- The device is a setting: `train.device` in each JSON file.
- Seg trains on CPU (`"cpu"` in `seg.json`).
- Rec trains on ROCm (`"cuda"` in `rec.json`). GPU processes run with `HSA_OVERRIDE_GFX_VERSION=11.0.0`.
- `python train.py <seg|rec> --check` runs one real optimizer update at the configured batch size on the configured device, without writing checkpoints or logs. Run it before a long run.

## Consequences
- Seg training is slow. About 3h 49m covered a bit under five epochs.
- Rec's 2,000-step run took about 6h 23m. Intermittent MIOpen timing warnings appeared but the run completed.
- MIOpen's "No suitable algorithm" does not by itself mean the Seg operation is unsupported. It means no usable convolution algorithm was found for that configuration at that time.
