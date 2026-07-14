#!/usr/bin/env bash
# serve.sh — Launch Qwen3.5-4B Q4_K_M on port 4821 as a fast daily-driver alternative.
# Benchmarks (2026-06-22): 1.7s cold load, 186ms TTFT, 18.8 tok/s decode, 9GB GTT.
# 4x faster load than Nex-N2-mini, 2x faster TTFT, identical decode speed, good quality.
# Use enable_thinking: false in chat_template_kwargs for latency-sensitive one-shot tasks.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

export HSA_OVERRIDE_GFX_VERSION=11.5.1

exec "${LLAMA_BIN:-$REPO_ROOT/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server}" \
    --model "${MODELS_DIR:-/server/ai/models}/bartowski/Qwen_Qwen3.5-4B-GGUF/Qwen_Qwen3.5-4B-Q4_K_M.gguf" \
    --host 127.0.0.1 \
    --port 4821 \
    --alias qwen3.5-4b \
    -ngl 999 \
    --flash-attn on \
    --jinja \
    -c 8192 \
    --parallel 1
