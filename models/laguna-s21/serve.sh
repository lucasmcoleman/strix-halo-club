#!/usr/bin/env bash
# serve.sh -- Laguna-S-2.1 Chadrock ROCmFP4 StrixKVSpine V4 for llama-swap (host process, port 4820).
#
# Poolside Laguna S 2.1 (118B-total / ~8B-active MoE, laguna arch) quantized to a
# 60.945 GiB ROCmFP4 GGUF. Agentic-coding / tool-use / long-context.
# HF: jcbtc/Laguna-S-2.1-Chadrock-ROCmFP4-StrixKVSpine-V4-GGUF (sha256 ea1d854a...).
#
# REQUIRES the Ciru ROCmFPX VULKAN Runtime V2 (ciru-ai/ROCmFPX @ 090e317b), built at
# engines/rocmfpx-laguna-src/build-laguna-strix-vulkan/. Despite the "ROCmFP4" name
# the execution backend is Vulkan/RADV, not HIP: this does NOT load in stock
# llama.cpp or the rocmfp4-llama HIP engine. Build:
#   engines/rocmfpx-laguna-src/scripts/build-laguna-strix-vulkan.sh
#
# Delegates to the runtime's validated V2 "safe" runner, which applies: Vulkan0,
# full offload, row split, Flash Attention on, 131072 ctx (V2 validated safe lane),
# F16/F16 KV, batch 2048 / ubatch 512, GGML_VK_MAX_NODES_PER_SUBMIT=10,
# GGML_VK_FA_MAX_WORKGROUPS_X_PER_DISPATCH=4, reasoning off, --jinja, and the
# release sampler (temp 1.0, top_p 1.0, top_k 20, min_p 0.0, repeat_penalty 1.0).
#
# Override engine dir or model path via a sibling .local.env (gitignored).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

ENGINE_DIR="${LAGUNA_ENGINE_DIR:-$REPO_ROOT/engines/rocmfpx-laguna-src}"
MODEL="${MODEL:-${MODELS_DIR:-/server/ai/models}/jcbtc/Laguna-S-2.1-Chadrock-ROCmFP4-StrixKVSpine-V4-GGUF/laguna-s-2.1-ROCmFP4-StrixKVSpine-v4.gguf}"

# Positional convention accepted by the runner: MODEL ALIAS HOST PORT CTX [BIN].
# BIN defaults to the runner's own build-laguna-strix-vulkan/bin/llama-server.
exec "$ENGINE_DIR/scripts/run-laguna-s21-rocmfp4-v4.sh" \
    "$MODEL" \
    "laguna-s21-rocmfp4-strixkvspine-v4" \
    "127.0.0.1" \
    "4820" \
    "131072"
