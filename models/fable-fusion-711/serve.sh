#!/usr/bin/env bash
# serve.sh -- DavidAU Qwen3.6-27B-Fable-Fusion-711 Uncensored Heretic NM-DAU-NEO-MAX
# MTP, Q8_0, for llama-swap (host process, port 4821).
#
# Qwen3.6-27B finetune (uncensored / "Heretic"), NEO IMATRIX quant, Q8_0 with an
# EMBEDDED MTP speculative-decoding head (nextn_predict_layers present in the GGUF;
# the non-MTP sibling has none). 28.16 GB. Vision via mmproj-F32.
# HF: DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF
#
# WHY THE MTP VARIANT: benched 2026-07-25 against the non-MTP Q8_0 sibling.
# Measured draft acceptance 89.7% and 90.6% at --spec-draft-n-max 2. DavidAU's
# stated rule is that acceptance BELOW 50% means the regular GGUF is faster; at
# ~90% the MTP quant wins clearly, and it was faster in every run. The non-MTP
# file was deleted after that result.
#
# SAMPLER (DavidAU "thinking mode, general tasks" preset). Two of these are load
# bearing for MTP and must not be casually raised: keep temp <= 1.0 and
# repeat-penalty at 1.0 -- the model card states higher values degrade MTP
# acceptance, which is the whole reason this quant is worth serving.
#
# Override engine binary or model path via a sibling .local.env (gitignored).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

MODEL_DIR="${MODELS_DIR:-/server/ai/models}/DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF"
MODEL="${MODEL:-$MODEL_DIR/Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-Q8_0.gguf}"
MMPROJ="${MMPROJ:-$MODEL_DIR/mmproj-F32.gguf}"
BIN="${ROCMFP4_BIN:-$REPO_ROOT/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server}"

exec "$BIN" \
    -m "$MODEL" \
    --mmproj "$MMPROJ" \
    -md "$MODEL" --spec-type draft-mtp --spec-draft-n-max 2 \
    -ngl 99 \
    -c 131072 \
    --parallel 1 \
    --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --repeat-penalty 1.0 \
    --jinja \
    --host 127.0.0.1 --port 4821
