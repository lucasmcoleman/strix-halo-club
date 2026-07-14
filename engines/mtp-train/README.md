# mtp-train — training an MTP draft head on consumer hardware

Experimental pipeline that trains a Multi-Token-Prediction (MTP) speculative
draft head for a model that shipped without one (target: Qwen3.5-4B), entirely
on the Strix Halo box (ROCm, unified memory). Rare-content disclaimer: this is
research tooling, not a recipe — it produced a working smoke test and a
plateaued full run (~31% top-1 at 581 chunks), not a production draft head.
The full story and go/no-go data: `reports/bench-2026-06-18/MTP-TRAINING-PLAN.md`
and `reports/bench-2026-06-18/MTP-EXPERIMENT-LOG.md`.

| File | Purpose |
|------|---------|
| `train_mtp_head.py` | Smoke-test trainer (NF4-quantized frozen trunk, trainable MTP head) |
| `train_mtp_head_fullrun.py` | Full training run variant (checkpointing, resume) |
| `run_smoke_test.sh` | Wrapper for the smoke test |
| `RESUME.sh` | Resume a crashed/aborted full run from the last checkpoint |
| `patch_mtp_gguf.py` | Graft a trained head's tensors into a GGUF (`mtp.*` tensors) |
| `*.manifest.json` | Provenance manifest for a converted artifact |

Requirements: a venv with **ROCm PyTorch ≥ 2.11** and **transformers ≥ 5.12**
(`qwen3_5_moe` support); set `PYTHON` or edit the venv path in the scripts, and
point `TRAIN_DATA` in the trainer at your JSONL dataset.

Training checkpoints (`checkpoints*/`, ~100GB) and output GGUFs are gitignored
— only the code and manifests are tracked.
