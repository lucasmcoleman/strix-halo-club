# Qwopus3.6-27B-v2 MTP — ROCmFPX MQ-Q5

Custom quant of a Qwen3.6-27B-class thinking model: a MagicQuant
evolutionary-search Q5-tier layout re-expressed in AMD-native
[ROCmFPX](https://github.com/charlie12345/ROCmFPX) tensor types
(Q6_0_ROCMFPX), with the embedded MTP/nextn head kept for self-draft
speculative decoding.

| Variant | Status | Headline | Notes |
|---------|--------|----------|-------|
| serve (native) | verified | ~14.8 tok/s tg with MTP (1.46×, 81% draft acceptance) | in daily production use behind llama-swap |

Weights (20.7GB, public):
[lmcoleman/Qwopus3.6-27B-v2-MTP-ROCmFPX-GGUF](https://huggingface.co/lmcoleman/Qwopus3.6-27B-v2-MTP-ROCmFPX-GGUF)

## Why this quant

PPL 6.6314 vs BF16 6.571 (wikitext-2, 100 chunks) — cuts stock Q4_K_M's
quantization loss by ~54% at similar size. ROCMFPX tensor types require the
ROCmFPX engine build (see `engines/rocmfp4-llama/README.md`); this is not a
portable K-quant.

## Serving

```bash
./serve.sh    # llama-server on 4815, MTP self-draft, 128K ctx, q8_0 KV
```

Engine binary resolves to `engines/rocmfpx-src/build-strix-rocmfp4/bin/llama-server`
(override with `ROCMFPX_BIN` in a gitignored sibling `.local.env`). MTP
verified 2026-07-06: 10.14 → 14.82 tok/s tg.
