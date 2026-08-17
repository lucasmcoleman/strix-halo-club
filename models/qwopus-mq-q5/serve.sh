#!/usr/bin/env bash
# serve.sh — Qwopus3.6-27B-v2-MTP ROCmFPX MQ-Q5 for llama-swap (host process, port 4815).
#
# MagicQuant evolutionary-search Q5-tier layout re-expressed in AMD-native ROCmFPX
# types (Q6_0_ROCMFPX). PPL 6.6314 vs BF16 6.571 (wikitext-2, 100 chunks) — cuts
# stock Q4_K_M's quantization loss by ~54%. 20.7GB on disk.
# HF: lmcoleman/Qwopus3.6-27B-v2-MTP-ROCmFPX-GGUF
#
# REQUIRES a ROCmFPX build (ROCMFPX tensor types + qwen35 arch + MTP
# --spec-type draft-mtp): https://github.com/charlie12345/ROCmFPX — see
# engines/rocmfp4-llama/README.md. Built/verified 2026-07-06: MTP speculative
# decoding via the embedded nextn head measured 1.46x tg (10.14 -> 14.82 t/s)
# at 81% draft acceptance.
# Override the engine binary via ROCMFPX_BIN in a sibling .local.env (gitignored).
#
# SAMPLER: Qwen/Qwen3.6-27B "Thinking mode for general tasks" profile —
# https://huggingface.co/Qwen/Qwen3.6-27B/raw/main/README.md — sampler-audit 2026-08-17.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

MODEL="${MODELS_DIR:-/server/ai/models}/lmcoleman/Qwopus3.6-27B-v2-MTP-ROCmFPX-GGUF/Qwopus3.6-27B-v2-MTP-GGUF-ROCMFPX-MQ-Q5.gguf"

exec "${ROCMFPX_BIN:-$REPO_ROOT/engines/rocmfpx-src/build-strix-rocmfp4/bin/llama-server}" \
    -m "$MODEL" \
    -md "$MODEL" --spec-type draft-mtp \
    -c 131072 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
    --jinja \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 \
    --host 127.0.0.1 --port 4815
