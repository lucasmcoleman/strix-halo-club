#!/usr/bin/env bash
# serve.sh — Launch Nex-N2-mini ROCmFP4 for llama-swap (host process, port 4814).
#
# Now fronted by nex_think_shim.py: the shim listens on 4814 (what llama-swap
# proxies to) and supervises the real llama-server on internal port 4824. The
# shim re-inserts the opening <think> tag that the chat template prefills into
# the prompt (so only </think> is generated) — this ROCmFP4 fork (build 9311)
# lacks `thinking_forced_open`, so it can't reconstruct it server-side.
#
# DO NOT edit the llama-server flags here — they live in nex_think_shim.py
# (LLAMA_CMD). ROCmFP4 tensors require the charlie12345/rocmfp4 build
# (see engines/rocmfp4-llama/ for clone+build instructions).
# Model flags (in the shim): -ngl 999, --flash-attn on, --jinja,
#   --reasoning on, --reasoning-format deepseek-legacy, -c 131072, --parallel 1.
# Context 128K: a ~10k-token agent session start needs headroom; KV is cheap here
#   (qwen3_5_moe, 2 KV heads / head_dim 256 → 128K f16 KV ≈ 10.7GB; total ~30GB).
#
# The shim needs a python with aiohttp. Set PYTHON_BIN in a sibling .local.env
# (gitignored) to pin a specific venv; defaults to python3 on PATH. cmdStop in
# llama-swap.yaml is `pkill -f nex_think_shim.py`; the shim kills its
# llama-server child on SIGTERM.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

export HSA_OVERRIDE_GFX_VERSION=11.5.1

exec "${PYTHON_BIN:-python3}" "$SCRIPT_DIR/nex_think_shim.py"
