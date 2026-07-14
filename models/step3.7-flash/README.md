# Step-3.7-Flash (MTP, vision)

198B-param sparse MoE vision-language model, ~11B active/token, 256K context,
three reasoning levels (low/medium/high). `model_type: step3p5` internally
(`Step3p5ForCausalLM`) — loads under llama.cpp's `step35` arch handler.

Source: **unsloth/Step-3.7-Flash-GGUF**, `UD-Q3_K_XL` (~89GB, 3 shards) + `mmproj-F16`.
MTP draft head from **stepfun-ai/Step-3.7-Flash-GGUF** `Step3.7-flash-mtp-Q8_0.gguf`
(~3.7GB) — shipped SEPARATELY (not embedded like the qwen3.6 recipe), loaded via
`--spec-draft-model` + `--spec-type draft-mtp`.

| Variant       | Status                          | Notes |
|---------------|---------------------------------|-------|
| llamacpp-rocm | verified (production daily use), MTP-tuned (n=2) | ghcr.io/ggml-org/llama.cpp:server-rocm @ 9592 (ac4cddeb0, 2026-06-11) |

## Why UD-Q3_K_XL
Largest quant that fully GPU-offloads on the ~112GB GTT pool while keeping MTP +
vision + full 256K context. Footprint ≈ 89 (weights) + 3.7 (MTP) + 4 (mmproj) +
~6.5 (q8_0 KV @256K) + ~4 (buffers) ≈ **107GB**.

Quant ladder considered (official + unsloth) on a 112GB GTT budget:
- Official IQ4_XS 105GB / Q4_K_S 111GB → over budget with MTP+vision.
- unsloth UD-IQ4_XS 95GB → fits text-only (drop vision); true 4-bit.
- **unsloth UD-Q3_K_XL 89GB → fits with MTP+vision+256K** (chosen; dynamic Q3≈Q4).
- REAP route (cerebras 3.5 / tcclaviger 3.7-240REAP): rejected — 3.7-240REAP is a
  gentle 17% expert prune (288→240) whose only quant (MXFP416, 115GB, vLLM) is
  *bigger* than unsloth's full-model 4-bit and ships no MTP; loses the llama.cpp path.

## KV cache is cheap here
Hybrid attention: 12/45 layers full-attention, 33/45 sliding-window-512. So KV
barely grows with context — q8_0 KV @256K ≈ 6.5GB. Context length was never the
constraint; model size was.

## MTP sweep (2026-06-17, greedy/temp 0, 2 prompts × 300 tok)
n-max=2 is optimal. The draft head reliably predicts only ~1 extra token
(accepted count plateaus ~340/600 regardless of n); n>2 just drafts tokens that
get rejected, and the overhead drags tg *below* no-MTP by n=4.

| n_max | tg tok/s | accept % | drafted |
|-------|----------|----------|---------|
| none  | 18.55    | —        | —       |
| **2** | **21.33**| 59.9     | 543     |
| 3     | 20.00    | 45.1     | 760     |
| 4     | 16.33    | 33.9     | 1013    |
| 5     | 14.88    | 27.5     | 1253    |

n=2 ⇒ +15% over no-MTP. (Greedy acceptance; temp 1.0 production will be a touch
lower/noisier.) Sweep harness: /tmp/step37-mtp-sweep.sh, CSV /tmp/step37-mtp-sweep.csv.

## Quirks / open
- MTP cross-source pairing (unsloth main + official stepfun draft head) WORKS:
  both derive from stepfun-ai/Step-3.7-Flash (same vocab/hidden 4096). Verified
  loading + ~60% draft acceptance. If draft-mtp ever errors at startup, drop the
  4 `--spec-*` flags to run without MTP (functional, just no speedup).
- Card-recommended runtime: `--flash-attn on -b 2048 -ub 2048 --temp 1.0`.
- Reasoning level (low/medium/high) selected per-request via the chat template
  (served through `--jinja`), not a CLI flag.
- q8_0 KV vs f16 not A/B tested (inherited convention, open-questions #3).
- Vision via `--mmproj`; not exercised by verify.sh.
- Decode ~21 tok/s with MTP n=2 at low context (198B MoE, ~11B active). Long-ctx
  tg not yet benchmarked.

## Memory
~107GB total → UNGROUPED in llama-swap (default group, swap:true): mutually
exclusive with ds4/vLLM/Whisper and unloaded by the exclusive Qwen3.6 group.
Must never coexist with another large model on this 128GB box.
