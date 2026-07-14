# Quantization on a 128GB unified-memory box

The constraint isn't "fit in 24GB" (3090 world) — it's bandwidth (~212GB/s GPU-internal)
and total-system headroom. Bigger quants are affordable; tokens/sec pays the price.

| Format | Used by | Sweet spot here |
|---|---|---|
| Q4_K_M | llama.cpp dense | default for ≤32B dense (Qwen3.6-27B = ~17GB) |
| MXFP4_MOE | llama.cpp MoE | large MoE (GPT-OSS-120B = ~60GB, Qwen3.6-35B-A3B) |
| IQ2_XXS + imatrix | llama.cpp/ds4 | extreme: DeepSeek V4 Flash 81GB — quality needs imatrix calibration |
| AWQ INT4 / compressed-tensors | vLLM | ~3x faster than bf16 on this GPU (Qwen3.5-27B: ~10 vs ~3.3 tok/s) |
| KV q8_0 | llama.cpp | INHERITED default for huge contexts; vs f16 untested (open-questions #3) |

Working rule: prefer the largest quant that leaves room for KV at your target
context + ~10GB system headroom. For imatrix work, keep a calibration corpus
(e.g. wikitext-2) on local disk.
