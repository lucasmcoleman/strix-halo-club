# Qwen3.5-4B Q4_K_M — the fast daily driver

Answers "what's the fastest *useful* model on this box?" — optimized for cold
load + TTFT rather than raw decode. Found via the 2026-06-22 overnight bench
(`reports/overnight-2026-06-22/FALLBACK-faster-driver.md`).

| Variant | Status | Headline | Notes |
|---------|--------|----------|-------|
| serve (native) | benchmarked† | 1.7s cold load, 186ms TTFT, ~18.8 tok/s decode, 9GB | † via `reports/overnight-2026-06-22/bench/` harness, not bench.sh |

Why it earns a recipe: it matches a 35B-class MoE's decode speed on this
hardware while loading 4–5× faster and using a third of the memory —
intelligence grade ~78.6 vs the 35B's ~83 (details in the FALLBACK report).
Honest caveats: tool-calling ~10 pts lower, weak multi-turn — for deep agentic
chains prefer nex-n2-mini.

## Serving

```bash
./serve.sh          # llama-server on port 4821 via the ROCmFP4 fork build
```

Uses the fork binary from `engines/rocmfp4-llama-src/` (see
`engines/rocmfp4-llama/README.md` to clone+build) and the GGUF from
`$MODELS_DIR/bartowski/Qwen_Qwen3.5-4B-GGUF/` (2.8 GB download from
[bartowski/Qwen_Qwen3.5-4B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF)).
Also works with any upstream llama.cpp build — nothing in the 4B needs the
fork's FP4 kernels; the fork binary is just what's already on disk here.

## Quirks
- `enable_thinking: false` in `chat_template_kwargs` for latency-sensitive
  one-shot calls — thinking mode costs the TTFT advantage.
- Pair with llama-swap `ttl` for on-demand serving; cold load is cheap (1.7s).
