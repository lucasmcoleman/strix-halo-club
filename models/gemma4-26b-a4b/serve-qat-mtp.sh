#!/usr/bin/env bash
# serve-qat-mtp.sh: Google Gemma 4 26B-A4B QAT (unsloth UD-Q4_K_XL) + MTP head.
#
# MoE: 26.1B total / ~3.8B active, 128 experts top-8. Official Google QAT
# (q4_0-trained), unsloth dynamic UD-Q4_K_XL repack, 13.3 GiB. MTP speculative
# decoding via the separate Q8_0 draft head (443 MiB) — Gemma 4's official
# "assistant" MTP head, passed explicitly with -md since auto-discovery only
# works with -hf. Vision (mmproj) intentionally omitted: text-only bench/serve.
# HF: unsloth/gemma-4-26B-A4B-it-qat-GGUF
#
# --spec-draft-n-max 4 is the unsloth model-card default for this MoE; not yet
# A/B-validated here (the qwen3.6-35b MoE wanted 2, the dense 27B wanted 3).
#
# SAMPLER (Google/unsloth recommended): temp 1.0, top_p 0.95, top_k 64.
# MTP acceptance is sampler-sensitive; keep repeat_penalty 1.0.
#
# Override engine binary or model path via a sibling .local.env (gitignored).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

MODEL_DIR="${MODELS_DIR:-/server/ai/models}/unsloth/gemma-4-26B-A4B-it-qat-GGUF"
MODEL="${MODEL:-$MODEL_DIR/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf}"
# -mtpfix: unsloth's 2026-07-17 head regeneration targets a newer llama.cpp than
# this engine (b9311): metadata keys use gemma4-assistant.* (hyphen; b9311 reads
# gemma4_assistant.*) and the projections are named nextn.{pre,post}_projection
# (b9311 expects mtp.*). The -mtpfix file is a local gguf-py rewrite with both
# renames applied; regenerate it if the head is re-downloaded.
MTP_DRAFT="${MTP_DRAFT:-$MODEL_DIR/MTP/mtp-gemma-4-26B-A4B-it-Q8_0-mtpfix.gguf}"
BIN="${ROCMFP4_BIN:-$REPO_ROOT/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server}"

exec "$BIN" \
    -m "$MODEL" \
    -md "$MTP_DRAFT" \
    --spec-type draft-mtp \
    --spec-draft-n-max 4 \
    -ngl 99 \
    -c 131072 \
    --parallel 1 \
    --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 --repeat-penalty 1.0 \
    --jinja \
    --host 127.0.0.1 --port 4825
