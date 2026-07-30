#!/usr/bin/env bash
# serve-qat.sh: Google Gemma 4 26B-A4B QAT (unsloth UD-Q4_K_XL), stock — no MTP.
# Control arm for the MTP-vs-stock question; see serve-qat-mtp.sh for model notes.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

MODEL_DIR="${MODELS_DIR:-/server/ai/models}/unsloth/gemma-4-26B-A4B-it-qat-GGUF"
MODEL="${MODEL:-$MODEL_DIR/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf}"
BIN="${ROCMFP4_BIN:-$REPO_ROOT/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server}"

exec "$BIN" \
    -m "$MODEL" \
    -ngl 99 \
    -c 131072 \
    --parallel 1 \
    --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 --repeat-penalty 1.0 \
    --jinja \
    --host 127.0.0.1 --port 4826
