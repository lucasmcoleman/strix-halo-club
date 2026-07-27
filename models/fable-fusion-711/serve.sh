#!/usr/bin/env bash
# serve.sh -- DavidAU Qwen3.6-27B-Fable-Fusion-711 Uncensored Heretic NM-DAU-NEO-MAX
# MTP, Q6_K, for llama-swap (host process, port 4821).
#
# Qwen3.6-27B finetune (uncensored / "Heretic"), NEO IMATRIX quant, Q6_K with an
# EMBEDDED MTP speculative-decoding head (nextn_predict_layers present in the GGUF;
# the non-MTP sibling has none). 22.38 GB. Vision via mmproj-F32.
# HF: DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF
#
# WHY THE MTP VARIANT (provisional, see README): benched against the non-MTP
# Q6_K sibling 2026-07-27, interleaved with a thermal cooldown, 4 cycles. MTP
# mean 7.05 tok/s vs stock 5.99, but a paired t-test on the per-cycle
# differences gives t(3)=1.92 against a critical 3.182 and a 95% CI of
# (-0.71, +2.85) that includes zero. The speed advantage is NOT established at
# n=4; it was briefly written up as a "1.18x win", which was an over-read of the
# mean. Draft acceptance (90.8 to 91.8%) is solid and not in dispute.
# Settle it with: scripts/ab.sh, 8 or more cycles.
#
# Do NOT trust a sequential A/B on this box: running all of one arm and then all
# of the other confounds arm with heat soak. A sequential run of this same pair
# reported 6.21 vs 6.00 ("within noise") purely because the second arm inherited
# a hot box. Interleave and cool between arms.
#
# SAMPLER (DavidAU "thinking mode, general tasks" preset). Two of these are load
# bearing for MTP and must not be casually raised: keep temp <= 1.0 and
# repeat-penalty at 1.0 -- the model card states higher values degrade MTP
# acceptance, which is the whole reason this quant is worth serving.
#
# MEMORY: `-md <same file>` makes llama.cpp load the model a SECOND time as the
# draft, so this recipe costs roughly 2x22GB of weights plus TWO contexts:
# measured 56-58GB resident at -c 131072. The draft KV types (-ctkd/-ctvd q8_0)
# are REQUIRED, not an optimization: without them the Q8_0 build OOMed at load
# ("ROCm error: out of memory" in ggml_backend_sched_reserve).
# Q6_K replaced Q8_0 here specifically for footprint: Q8_0 needed ~84GB, which
# only fit on an otherwise-quiet box. Q6_K at ~56GB leaves real headroom.
# Still belongs in llama-swap's gpu-exclusive-heavy group.
#
# Override engine binary or model path via a sibling .local.env (gitignored).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
[[ -f "$SCRIPT_DIR/.local.env" ]] && source "$SCRIPT_DIR/.local.env"

MODEL_DIR="${MODELS_DIR:-/server/ai/models}/DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF"
MODEL="${MODEL:-$MODEL_DIR/Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-Q6_K.gguf}"
MMPROJ="${MMPROJ:-$MODEL_DIR/mmproj-F32.gguf}"
BIN="${ROCMFP4_BIN:-$REPO_ROOT/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server}"

# Speculative decoding is on by default; the stock.conf variant sets
# FABLE_MTP=off so scripts/ab.sh can serve the plain quant through this same
# script. Draft KV types only apply when a draft model is loaded.
# With FABLE_MTP unset the argument list is identical to the long-serving
# production form; do not let the stock path change the default path.
SPEC_ARGS=()
if [[ "${FABLE_MTP:-on}" == "on" ]]; then
  SPEC_ARGS=(-md "$MODEL"
             --spec-type draft-mtp
             --spec-draft-n-max "${SPEC_N:-2}"
             -ctkd q8_0 -ctvd q8_0)
fi

exec "$BIN" \
    -m "$MODEL" \
    --mmproj "$MMPROJ" \
    "${SPEC_ARGS[@]}" \
    -ngl 99 \
    -c 131072 \
    --parallel 1 \
    --flash-attn on \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --repeat-penalty 1.0 \
    --jinja \
    --host 127.0.0.1 --port 4821
