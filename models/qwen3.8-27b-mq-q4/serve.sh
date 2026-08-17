#!/bin/bash
# qwen3.8-27b-mq-q4: lmcoleman Qwen3.8-27B MagicQuant Q4_K_M hybrid,
# served on the VULKAN ling-src fork build.
#
# Why THIS file: the ROCmFPX render of the same config measured PPL 6.9240 vs
# this file's 6.7522 (same instrument, ctx512/chunks100, 2026-08-16) — a +2.5%
# quality gap. Smarts over speed rule → the MagicQuant original serves.
# Why THIS build: fastest K-quant path measured on this box — 13.71 tok/s tg,
# 348 tok/s pp (bench-history 2026-08-16; ROCm build: 12.63 tg).
# Quality: PPL +0.25% vs BF16 6.7443 (campaign record, CPU instrument;
# 6.7522 on the GPU instrument).
# Vision: mmproj included. Tool calls: --jinja uses the embedded chat template
# (verified present pre-upload; the ThinkingCap lesson).
# Samplers: official thinking-mode recipe from the Qwen3.8-27B model card
# (temp 1.0 / top-p 0.95 / top-k 20 / min-p 0.0 / presence 0.0 / repeat 1.0).
# Added 2026-08-17 — before this, clients that sent no sampler params got
# llama-server defaults (temp 0.8 / top-k 40 / min-p 0.05), matching no
# recommended profile. Clients can still override per-request.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

export HSA_OVERRIDE_GFX_VERSION=11.5.1
ENGINE="${QWEN38_ENGINE_DIR:-$REPO_ROOT/engines/rocmfpx-ling-src/build-ling-strix-vulkan}"
BIN="${QWEN38_SERVER_BIN:-$ENGINE/bin/llama-server}"
export LD_LIBRARY_PATH="$ENGINE/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
MODEL="${MODEL:-${MODELS_DIR:-/server/ai/models}/lmcoleman/Qwen3.8-27B-MagicQuant-GGUF/Qwen3.8-27B-Q4_K_M.gguf}"
MMPROJ="${MMPROJ:-${MODELS_DIR:-/server/ai/models}/lmcoleman/Qwen3.8-27B-MagicQuant-GGUF/mmproj-Qwen3.8-27B-f16.gguf}"
PORT="${PORT:-4831}"
CTX="${CTX:-131072}"
LOG="${QWEN38_LOG:-$SCRIPT_DIR/serve.log}"

echo "=== $(date -Is) starting qwen3.8-27b-mq-q4 ctx=$CTX port=$PORT ===" >> "$LOG"
exec >>"$LOG" 2>&1
exec "$BIN" \
    -m "$MODEL" \
    --mmproj "$MMPROJ" \
    --alias "qwen3.8-27b-mq-q4" \
    --host 127.0.0.1 --port "$PORT" \
    -ngl 999 -c "$CTX" \
    --flash-attn on \
    --jinja \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --presence-penalty 0.0 --repeat-penalty 1.0 \
    --parallel 1
