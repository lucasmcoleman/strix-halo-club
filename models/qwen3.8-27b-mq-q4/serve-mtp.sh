#!/bin/bash
# qwen3.8-27b-mq-q4-mtp: SAME model as serve.sh (MagicQuant Q4_K_M, Vulkan ling
# build) plus native MTP speculative decoding — TEST ENTRY, not the Hermes
# default until the A/B says so.
#
# Why: Qwen3.8-27B ships MTP head tensors (blk.64.nextn.*, verified present in
# our Q4_K_M 2026-08-17) and the ling build supports --spec-type draft-mtp.
# Field report (r/LocalLLaMA 1vqrt86): RX 6800 16GB Vulkan, draft-mtp+ngram-mod
# ~40 tok/s TG on IQ4 — ~2x our bandwidth, so ~20 tok/s may be reachable here
# vs 13.71 baseline. Tuning notes from that thread: judge by end-to-end tok/s,
# NEVER by acceptance % (p-min 0.85 measured 7.4% SLOWER on a 5090 — it
# suppresses drafts); ngram-mod helps agentic/tool-call traffic. Draft KV left
# at default f16 — KV quant is a 16GB-VRAM tactic and q4 KV degrades
# long-context tool calling; we have GTT to spare.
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
PORT="${PORT:-4832}"
CTX="${CTX:-131072}"
LOG="${QWEN38_MTP_LOG:-$SCRIPT_DIR/serve-mtp.log}"
# A/B 2026-08-19 (bench-history): baseline 11.82 / draft-mtp 14.54 /
# draft-mtp,ngram-mod 17.66 tok/s — ngram-mod combo conclusive winner, all
# per-cycle deltas same-sign, acceptance 84.6% at temp 1.0.
SPEC_TYPE="${SPEC_TYPE:-draft-mtp,ngram-mod}"
SPEC_NGRAM_ARGS="${SPEC_NGRAM_ARGS:---spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 32}"

echo "=== $(date -Is) starting qwen3.8-27b-mq-q4-mtp ctx=$CTX port=$PORT spec=$SPEC_TYPE ===" >> "$LOG"
exec >>"$LOG" 2>&1
exec "$BIN" \
    -m "$MODEL" \
    --mmproj "$MMPROJ" \
    --alias "qwen3.8-27b-mq-q4-mtp" \
    --host 127.0.0.1 --port "$PORT" \
    -ngl 999 -c "$CTX" \
    --flash-attn on \
    --jinja \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --presence-penalty 0.0 --repeat-penalty 1.0 \
    --spec-type "$SPEC_TYPE" \
    --spec-draft-n-max 2 \
    $SPEC_NGRAM_ARGS \
    --parallel 1
