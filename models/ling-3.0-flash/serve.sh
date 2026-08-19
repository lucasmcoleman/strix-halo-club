#!/usr/bin/env bash
# serve.sh -- Ling-3.0-flash ROCmFP4-STRIX-MTP for llama-swap (host process, port 4829).
#
# inclusionAI Ling-3.0-flash (124B-total / 5.1B-active MoE, `bailingmoe3` arch,
# hybrid 35 KDA + 7 gated-MLA layers). Q4_0_ROCMFP4_STRIX quant, 69.7 GB across
# 2 shards, with the MTP/NextN head preserved (Q8_0) for draft-mtp speculative
# decoding, and SwiGLU clamp metadata baked in (required: without the clamps,
# GGUF inference corrupts occasional tokens).
# HF: raulvidis/Ling-3.0-flash-ROCmFP4-STRIX-MTP-GGUF
#
# REQUIRES the ROCmFPX fork with bailingmoe3 + MTP support (charlie12345/ROCmFPX
# PRs #56/#57, merged 2026-08-06), built VULKAN-only at
# engines/rocmfpx-ling-src/build-ling-strix-vulkan/ (HIP source rebuilds are
# blocked on this host; the fork's Vulkan/RADV backend is the validated path,
# same pattern as laguna-s21). Does NOT load in stock llama.cpp or the b9311
# rocmfp4-llama HIP engine (no bailingmoe3 there).
#
# Flags derive from the quant author's measured-optimal Strix Halo config,
# adapted for llama-swap daily serving: ctx 131072 (not the 1M showcase config;
# KV is cheap on hybrid-linear: only the 7 MLA layers carry real KV),
# default mmap (--no-mmap double-buffers on the Vulkan path and OOMs the box).
# Sampling per the model card: temp 0.6, top-p 0.95, top-k 20. Thinking mode
# is enabled by default by the chat template; disable per request via
# chat_template_kwargs {"enable_thinking": false}.
#
# Override engine dir or model path via a sibling .local.env (gitignored).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

# Startup guard (added 2026-08-14 after two incidents on this recipe: a
# --no-mmap OOM that killed the Hermes gateway, and a GPU wedge caused by
# rapid reload churn). Enforces, in order: device-lost latch, reload cooldown,
# memory fit (65GiB resident plus a 15GiB floor plus headroom for the 131072
# KV lane). Exit 75 makes llama-swap return a 502 instead of loading.
source "$REPO_ROOT/scripts/large-model-guard.sh"
large_model_guard "ling-3.0-flash" 85 "${LING_LOG:-$SCRIPT_DIR/serve.log}" 180 || exit 75
AVAIL_KB=$(awk '/MemAvailable/{print $2}' /proc/meminfo)

ENGINE_DIR="${LING_ENGINE_DIR:-$REPO_ROOT/engines/rocmfpx-ling-src}"
BIN="${LING_SERVER_BIN:-$ENGINE_DIR/build-ling-strix-vulkan/bin/llama-server}"
MODEL="${MODEL:-${MODELS_DIR:-/server/ai/models}/raulvidis/Ling-3.0-flash-ROCmFP4-STRIX-MTP-GGUF/Ling-3.0-flash-ROCmFP4-STRIX-MTP-Q4_0-00001-of-00002.gguf}"
PORT="${PORT:-4829}"
CTX="${CTX:-131072}"

# llama-swap does not journal upstream stderr, so a crash during load is
# otherwise invisible ("upstream command exited prematurely" and nothing else).
# Log to a file, keeping exec so llama-swap's SIGTERM reaches llama-server
# directly. A clean shutdown is what prevents the GTT/GEM leak.
LOG="${LING_LOG:-$SCRIPT_DIR/serve.log}"
echo "=== $(date -Is) starting ling-3.0-flash ctx=$CTX port=$PORT avail=$((AVAIL_KB/1048576))GiB ===" >> "$LOG"

exec >>"$LOG" 2>&1
exec "$BIN" \
    -m "$MODEL" \
    --alias "ling-3.0-flash" \
    --host 127.0.0.1 --port "$PORT" \
    -ngl 999 -c "$CTX" \
    --fit off \
    --flash-attn on \
    --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0.5 \
    --temp 0.6 --top-p 0.95 --top-k 20 \
    --jinja
