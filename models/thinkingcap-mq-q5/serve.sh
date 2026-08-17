#!/usr/bin/env bash
# serve.sh — ThinkingCap-Qwen3.6-27B MagicQuant Q5 (MTP + vision) for llama-swap
# (host process, port 4816).
#
# MagicQuant evolutionary Q5-tier hybrid (uniform Q6_K layout), PPL 6.8270 vs
# BF16 6.7803. Portable K-quant. Serves with BOTH:
#   - MTP speculative decoding via the embedded nextn head (self-draft): ~1.6-2x tg
#   - vision via the mmproj projector (Qwen3.5-VL image input)
# Both verified working together (2026-07-09): text tg ~15 t/s w/ MTP + correct
# image description in one server. HF: lmcoleman/ThinkingCap-Qwen3.6-27B-MagicQuant-GGUF
#
# Uses a ROCmFPX build (https://github.com/charlie12345/ROCmFPX — has qwen35
# arch + MTP --spec-type draft-mtp; a plain K-quant loads fine on it). See
# engines/rocmfp4-llama/README.md. Thinking model.
# Override the engine binary via ROCMFPX_BIN in a sibling .local.env (gitignored).
#
# SAMPLER: Qwen/Qwen3.6-27B "Thinking mode for general tasks" profile —
# https://huggingface.co/Qwen/Qwen3.6-27B/raw/main/README.md — sampler-audit 2026-08-17.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

MODEL="${MODELS_DIR:-/server/ai/models}/lmcoleman/ThinkingCap-Qwen3.6-27B-MagicQuant-GGUF/ThinkingCap-Qwen3.6-27B-Q5_K_M.gguf"
MMPROJ="${MODELS_DIR:-/server/ai/models}/lmcoleman/ThinkingCap-Qwen3.6-27B-MagicQuant-GGUF/mmproj-ThinkingCap-Qwen3.6-27B-f16.gguf"

exec "${ROCMFPX_BIN:-$REPO_ROOT/engines/rocmfpx-src/build-strix-rocmfp4/bin/llama-server}" \
    -m "$MODEL" \
    -md "$MODEL" --spec-type draft-mtp \
    --mmproj "$MMPROJ" \
    -c 32768 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    --jinja \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 \
    --host 127.0.0.1 --port 4816
