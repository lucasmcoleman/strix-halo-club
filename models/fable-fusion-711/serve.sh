#!/usr/bin/env bash
# serve.sh: DavidAU Qwen3.6-27B-Fable-Fusion-711 Uncensored Heretic NM-DAU-NEO-MAX
# Q6_K, stock quant, for llama-swap (host process, port 4821).
#
# Qwen3.6-27B finetune (uncensored, "Heretic"), NEO IMATRIX quant, Q6_K, stock
# (no embedded speculative-decoding head). Vision via mmproj-F32. Thinking
# model. 21.96 GiB file; measured 33 to 34GB resident at -c 131072 with q8_0
# KV. NOT an Anthropic Fable model: "Fable-Fusion" is DavidAU's label for a
# training mix that includes Fable reasoning traces; exposed names lead with
# qwen3.6-27b (see README).
# HF: DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF
#
# WHY STOCK: OQ#17 (docs/open-questions.md) resolved 2026-07-27 that the MTP
# and stock Q6_K quants are speed-indistinguishable at realistic cycle counts
# (8 interleaved cycles, t(7) = 0.710, 95% CI -0.519 to +0.963, includes
# zero). On the strength of that verdict the MTP file was removed the same
# day, on footprint grounds: 56 to 58GB resident (the draft path loads the
# model a second time) against 33 to 34GB for stock. Restore path: git
# history commit 96ad7df (the FABLE_MTP mechanism this file used to carry),
# plus re-downloading the MTP GGUF from
# DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF
# on Hugging Face.
#
# Do NOT trust a sequential A/B on this host: running all of one arm and then
# all of the other confounds arm with heat soak. See docs/open-questions.md
# OQ#16.
#
# SAMPLER (DavidAU "thinking mode, general tasks" preset): temp 1.0, top_p
# 0.95, top_k 20, min_p 0.0, repeat_penalty 1.0. This is DavidAU's recommended
# preset for the model, not a setting this recipe depends on.
#
# Override engine binary or model path via a sibling .local.env (gitignored).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

MODEL_DIR="${MODELS_DIR:-/server/ai/models}/DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF"
MODEL="${MODEL:-$MODEL_DIR/Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-Q6_K.gguf}"
MMPROJ="${MMPROJ:-$MODEL_DIR/mmproj-F32.gguf}"
BIN="${ROCMFP4_BIN:-$REPO_ROOT/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server}"

exec "$BIN" \
    -m "$MODEL" \
    --mmproj "$MMPROJ" \
    -ngl 99 \
    -c 131072 \
    --parallel 1 \
    --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --repeat-penalty 1.0 \
    --jinja \
    --host 127.0.0.1 --port 4821
