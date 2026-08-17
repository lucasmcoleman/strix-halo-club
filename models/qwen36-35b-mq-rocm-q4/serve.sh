#!/usr/bin/env bash
# serve.sh — Qwen3.6-35B-A3B ROCmFPX MagicQuant Q4 for llama-swap (host, port 4822).
#
# MagicQuant Q4-tier layout re-expressed in AMD-native ROCmFPX types. Built and
# measured by Foundry 2026-08-01 (the first run with a validated KL-probed
# sensitivity search — see MagicQuant commit 8c6a77a).
#
# Chosen for the speed/quality balance. Measured on wikitext-2, 100 chunks,
# BF16 baseline PPL 6.6128:
#
#            size       PPL     loss   pp512      tg128
#   ROCmFPX  21.2 GiB  6.7680  +2.35%  808 t/s   33.75 t/s
#   MagicQ.  20.2 GiB  6.6876  +1.13%  408 t/s   13.88 t/s
#
# 2.0x prompt processing and 2.4x generation for 1.2pp of perplexity.
#
# The sibling mq-q5 and mq-q6 renderings were NOT published: ROCmFPX has no
# 5-bit type, so a Q5 tier rounds up past Q6 (27.5 vs 26.9 GiB), and both were
# strictly dominated by this Q4 -- bigger, worse, and (q6, measured) less than
# half the speed. Foundry now refuses such renders (commit 2cb5a2f).
#
# REQUIRES a ROCmFPX build (fork-only tensor types + qwen35moe arch + MTP).
# Override the engine binary via ROCMFPX_BIN in a sibling .local.env.
#
# MTP: the model carries nextn_predict_layers=1 (4 nextn tensors), so it
# self-drafts via --spec-type draft-mtp like the other qwen35moe entries.
# Full 256K context (the model's native max). Only 2 KV heads x head_dim 256
# over 41 layers, so q8_0 KV is ~10.2 GiB at 256K -- 31.4 GiB resident total.
#
# SAMPLER: Qwen/Qwen3.6-35B-A3B "Thinking mode for general tasks" profile (note
# presence_penalty=1.5 here, differs from the 27B card's 0.0) —
# https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/README.md — sampler-audit 2026-08-17.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

MODEL="${MODELS_DIR:-/server/ai/models}/lmcoleman/Qwen3.6-35B-A3B-ROCmFPX-GGUF/Qwen3.6-35B-A3B-ROCMFPX-MQ-Q4.gguf"

exec "${ROCMFPX_BIN:-$REPO_ROOT/engines/rocmfpx-src/build-strix-rocmfp4/bin/llama-server}" \
    -m "$MODEL" \
    -md "$MODEL" --spec-type draft-mtp \
    -c 262144 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
    --jinja \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 1.5 --repeat-penalty 1.0 \
    --host 127.0.0.1 --port 4822
