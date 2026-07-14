# Qwen3.5-27B AWQ INT4 (vLLM)

The vLLM showcase recipe. NOTE: this is Qwen3.**5** (the AWQ quant that exists
for vLLM), distinct from the Qwen3.6 llama.cpp recipes.

| Variant | Status | Headline | Notes |
|---------|--------|----------|-------|
| vllm    | benchmarked | ~5.6 tok/s (gen) | seeded from production config |
| vllm-tuned | draft | n/a | OQ#4 experiment: mem-util 0.85, 16K ctx, no enforce-eager (port 4822) |

## Quirks
- AWQ INT4 (~18.5GiB) ≈ 3x faster than bf16 on this GPU (~10 vs ~3.3 tok/s, production obs.)
- **2026-06-12 bench result: ~5.6 tok/s (gen), median of 3×256 tokens**; notably lower than
  the ~10 tok/s production observation. Likely causes: Triton kernel JIT compilation penalty on
  first-inference requests (JIT warnings seen in logs), and/or the production config using
  higher gpu-memory-utilization or a warmed-up Triton cache. The INHERITED settings
  (gpu-memory-utilization=0.65, max-model-len=4096, enforce-eager) are untested A/B targets
  (open-questions #4); tuning may recover throughput.
- `--limit-mm-per-prompt '{"image":0,"video":0}'` required: VL model, vision
  encoder profiling otherwise eats memory at startup.
- INHERITED stack: gpu-memory-utilization=0.65, max-model-len=4096, enforce-eager.
  All three look conservative: prime A/B targets (open-questions #4).
