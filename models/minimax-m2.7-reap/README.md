# MiniMax-M2.7-REAP-139B-A10B (text, reasoning)

REAP-pruned MiniMax-M2.7: 139B total / ~10B active MoE (154 experts, top-8),
text-only, reasoning model (interleaved `<think>`). `model_type: minimax_m2`
(`MiniMaxM2ForCausalLM`): loads under llama.cpp's `minimax_m2` arch handler.

Source: **mradermacher/m51Lab-MiniMax-M2.7-REAP-139B-A10B-i1-GGUF**, `i1-Q4_K_M`
(~84GB, single file, imatrix). Base: dervig/m51Lab-MiniMax-M2.7-REAP-139B-A10B.

| Variant       | Status                    | Notes |
|---------------|---------------------------|-------|
| llamacpp-rocm | verified (production daily use) | ghcr.io/ggml-org/llama.cpp:server-rocm @ 9592 (ac4cddeb0). ~24.6 tok/s decode (low ctx) |

## Quant/context choice: "balance"
Q4_K_M (~84GB) @ **128K** ctx. Unlike Step-3.7, M2.7 is **full-attention GQA**
(62 layers, 8 KV heads, no sliding-window) so KV is expensive: q8_0 KV ≈ 0.12 GB
per 1K tokens -> ~16GB @128K, ~24GB @192K. Footprint @128K ≈ 84 + 16 + ~4 buffers
≈ **104GB**, inside the ~112GB GTT pool. Native ctx is 192K but full 192K at this
quant (+24GB KV) would crowd the budget; 128K is the balance pick.

Ladder vs the 112GB GTT (model + q8_0 KV + ~4GB buffers):
- Q5_K_M 98.8GB -> fits only to ~48–56K ctx.
- **Q4_K_M 84GB @128K ≈ 104GB (chosen)**; Q4_K_S 79GB / IQ4_XS 74GB reach full 192K.
- Q6_K 114GB -> over GTT by itself.

## Quirks / open
- Text-only: no mmproj. No MTP/eagle head in this repo, so straight decode (no spec).
- Card-recommended sampling: `temp 1.0 / top_p 0.95 / top_k 40` (set in recipe).
- `n_ctx_seq (131072) < n_ctx_train (196608)` warning at load is expected (ctx capped).
- q8_0 KV vs f16 not A/B tested (inherited convention).
- Long-ctx tg / memory at full 128K KV not yet benchmarked (low-ctx only).

## Memory
~104GB @128K -> UNGROUPED in llama-swap (default group, swap:true): mutually
exclusive with ds4/step3.7/vLLM/Whisper and unloaded by the Qwen3.6 group.
Must never coexist with another large model on this 128GB box.
