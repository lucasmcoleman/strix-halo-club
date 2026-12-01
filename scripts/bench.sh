#!/usr/bin/env bash
# bench.sh <model> <variant> — standardized benchmark, results to models/<model>/results/.
#
# llamacpp-* variants: llama-bench (full-rocm/full-vulkan image), pp512/tg128 at
#   depths 0/4096/16384/32768 — conditions match kyuz0/amd-strix-halo-toolboxes grids.
# everything else: API throughput probe (3 runs of 256 generated tokens, measures
#   prefill-included wall time + tok/s from usage).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

(( $# == 2 )) || { echo "Usage: bench.sh <model> <variant>"; exit 2; }
MODEL="$1"; VARIANT="$2"
require_env_file
load_recipe "$MODEL" "$VARIANT"

# Optional env knobs for A/B runs:
#   BENCH_TAG        suffix for the results filename (e.g. "kvq8")
#   BENCH_EXTRA_ARGS extra llama-bench args, word-split (e.g. "-ctk q8_0 -ctv q8_0")
BENCH_TAG="${BENCH_TAG:-}"
BENCH_EXTRA_ARGS="${BENCH_EXTRA_ARGS:-}"

STAMP=$(date +%Y%m%d-%H%M%S)
OUT="$RECIPE_DIR/results/$STAMP-$VARIANT${BENCH_TAG:+-$BENCH_TAG}"
mkdir -p "$RECIPE_DIR/results"

write_meta() {
  {
    echo "date: $(date -Iseconds)"
    echo "model: $MODEL  variant: $VARIANT"
    echo "kernel: $(uname -r)"
    # GPU-relevant kernel params only — full /proc/cmdline leaks host disk
    # layout into public bench reports (exposure review 2026-08-19)
    echo "cmdline_gpu_relevant: $(tr ' ' '\n' </proc/cmdline | grep -E 'amdgpu|ttm|iommu|hugepage|gttsize' | tr '\n' ' ')"
    echo "ram_total_gb: $(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)"
    [[ -n "$BENCH_EXTRA_ARGS" ]] && echo "extra_args: $BENCH_EXTRA_ARGS" || true
    [[ -n "${1:-}" ]] && echo "image: $1 ($(docker image inspect "$1" --format '{{.Id}}' 2>/dev/null | cut -c1-19))" || true
  } > "$OUT.meta"
}

if [[ "$VARIANT" == llamacpp-rocm || "$VARIANT" == llamacpp-vulkan ]]; then
  # Extract model path from the overlay's rendered config
  GGUF=$(compose -f "$COMPOSE_FILE" config | grep -A1 -- '- --model$' | tail -1 | sed 's/^ *- //')
  [[ "$GGUF" == /models/* ]] || die "could not extract model path from overlay (got: $GGUF)"
  MODELS_DIR_VAL=$(grep -E '^MODELS_DIR=' "$ENV_FILE" | cut -d= -f2)
  MODELS_DIR_VAL="${MODELS_DIR_VAL:-${MODELS_DIR:-}}"
  [[ -n "$MODELS_DIR_VAL" ]] || die "MODELS_DIR is not set in $ENV_FILE or the environment"

  if [[ "$VARIANT" == llamacpp-rocm ]]; then
    IMG=ghcr.io/ggml-org/llama.cpp:full-rocm
    BENCH_BIN=/app/llama-bench
    DEVICES=(--device /dev/kfd --device /dev/dri/renderD128)
    ENVS=(-e "HSA_OVERRIDE_GFX_VERSION=$(grep -E '^HSA_OVERRIDE_GFX_VERSION=' "$ENV_FILE" | cut -d= -f2)")
  else
    # upstream full-vulkan is broken on gfx1151 (GGML_BACKEND_DL=ON); use kyuz0 community build
    IMG=docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv
    BENCH_BIN=/usr/bin/llama-bench
    DEVICES=(--device /dev/dri)
    ENVS=()
  fi
  docker pull -q "$IMG" >/dev/null
  write_meta "$IMG"
  warn_if_low_memory "$MIN_FREE_GB"
  echo "llama-bench: pp512/tg128 at depths 0,4096,16384,32768 (this takes a while) ..."
  docker run --rm "${DEVICES[@]}" "${ENVS[@]}" \
    --group-add "$(getent group render | cut -d: -f3)" \
    --group-add "$(getent group video  | cut -d: -f3)" \
    --security-opt seccomp=unconfined --ipc host \
    -v "$MODELS_DIR_VAL:/models:ro" \
    --entrypoint "$BENCH_BIN" "$IMG" \
    -m "$GGUF" -fa 1 -mmp 0 -p 512 -n 128 -d 0,4096,16384,32768 ${BENCH_EXTRA_ARGS} -o csv \
    | tee "$OUT.csv"
else
  write_meta ""
  "$REPO_ROOT/scripts/launch.sh" "$MODEL" "$VARIANT" up
  echo "API throughput probe: 3 x 256 tokens ..."
  echo "run,prompt_tokens,completion_tokens,wall_seconds,gen_tok_per_sec" > "$OUT.csv"
  for i in 1 2 3; do
    T0=$(date +%s.%N)
    RESP=$(curl -fsS -m 600 "http://127.0.0.1:${PORT}${BASE_PATH}/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\": \"${MODEL_NAME}\",
           \"messages\": [{\"role\": \"user\", \"content\": \"Write a detailed essay about the history of computing.\"}],
           \"max_tokens\": 256, \"temperature\": 0}")
    T1=$(date +%s.%N)
    printf '%s' "$RESP" | python3 -c '
import json, sys
resp = json.load(sys.stdin)
i, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
u = resp.get("usage", {})
ct = u.get("completion_tokens", 0); pt = u.get("prompt_tokens", 0)
wall = t1 - t0
print(f"{i},{pt},{ct},{wall:.2f},{ct/wall:.2f}")
' "$i" "$T0" "$T1" >> "$OUT.csv"
  done
  cat "$OUT.csv"
  # Stability of the probe itself. A wide spread here means the host was not
  # controlled during the run (heat soak, a resident model, background traffic),
  # so the mean is not a number to quote or to compare against another run.
  warn_if_unstable "$MODEL/$VARIANT gen_tok_per_sec" 10 \
    $(awk -F, 'NR>1 {print $5}' "$OUT.csv")
  [[ "$TYPE" != "external" ]] && "$REPO_ROOT/scripts/launch.sh" "$MODEL" "$VARIANT" down
fi
c_green "Results: $OUT.csv (+ .meta)"
echo "Commit them: git add models/$MODEL/results && git commit -m 'bench: $MODEL/$VARIANT'"
