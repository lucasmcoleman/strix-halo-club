# ThinkingCap-Qwen3.6-27B: MagicQuant Q5 (MTP + vision)

Custom quant of a Qwen3.6-27B thinking VLM: MagicQuant evolutionary Q5-tier
hybrid on a uniform Q6_K layout, a **portable K-quant** (loads on any
llama.cpp), served here with a [ROCmFPX](https://github.com/charlie12345/ROCmFPX)
build for MTP support.

| Variant | Status | Headline | Notes |
|---------|--------|----------|-------|
| serve (native) | verified | ~15 tok/s tg with MTP + working vision, one server | in daily production use behind llama-swap |

Weights (public):
[lmcoleman/ThinkingCap-Qwen3.6-27B-MagicQuant-GGUF](https://huggingface.co/lmcoleman/ThinkingCap-Qwen3.6-27B-MagicQuant-GGUF)

## Combined MTP and vision

Both of these run **simultaneously** in one llama-server (verified
2026-07-09):
- MTP speculative decoding via the embedded nextn head (self-draft, ~1.6–2× tg)
- vision input via the mmproj projector (Qwen3.5-VL)

PPL 6.8270 vs BF16 6.7803 (wikitext-2). Quality-per-GB rationale mirrors
qwopus-mq-q5; unlike it, this quant is portable beyond the ROCmFPX engine
(MTP flags need the fork; plain serving does not).

## Serving

```bash
./serve.sh    # llama-server on 4816, MTP + mmproj, 32K ctx, q8_0 KV
```

Engine binary resolves to `engines/rocmfpx-src/build-strix-rocmfp4/bin/llama-server`
(override with `ROCMFPX_BIN` in a gitignored sibling `.local.env`).
