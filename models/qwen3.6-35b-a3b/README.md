# Qwen3.6-35B-A3B (MoE, MTP, vision)

MoE 35B (3B active) with embedded MTP draft head (single GGUF) + vision projector.
Source: unsloth/Qwen3.6-35B-A3B-MTP-GGUF, MXFP4_MOE (~21GB) + mmproj-F32.

| Variant         | Status | Headline | Notes |
|-----------------|--------|----------|-------|
| llamacpp-rocm   | draft  | —        | seeded from production config (in daily use); not yet benchmarked with bench.sh |
| llamacpp-vulkan | draft  | —        | not yet benchmarked |

## Quirks

- **--parallel 1 (production validated)**: np=2 gave +7% single-request throughput but
  -19% concurrent aggregate — the A3B MoE is compute-bound on one GPU — and halves
  per-slot context. np=4 caused "exceeds context size" failures in long sessions.
  np=1 is the correct setting for this model on this hardware.
- **MTP n=2 (not n=3)**: The MoE MTP head behaves differently from the dense 27B's.
  n=3 is the 27B setting; n=2 is correct for 35B-A3B.
- **KV cache q8_0 INHERITED**: q8_0 KV vs f16 quality/speed never A/B tested
  (open-questions #3). Setting carried over from production unchanged.
- Vision inputs go through --mmproj; not exercised by verify.sh yet.

## Memory

~21GB weights + KV (grows with context) → MIN_FREE_GB=30.
