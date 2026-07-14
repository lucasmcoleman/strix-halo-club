#!/usr/bin/env bash
# DEPRECATED: superseded by overnight-suite.sh — kept for reference only.
# One-shot unattended re-bench for recipes whose earlier numbers were taken
# while the box was busy with interactive use. Safe to run from cron/systemd:
# refuses to start if the GPU/memory look busy, logs everything, tears down
# after each bench (bench.sh handles per-recipe lifecycle).
#
# Usage: rebench-overnight.sh [model variant]...   (default: the 2026-06-11
# contaminated set: qwen3.6-27b on both backends, plus qwen3.5-27b-awq to get
# a warm-Triton vLLM number)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p .run
LOG=".run/rebench-$(date +%Y%m%d-%H%M%S).log"
exec >>"$LOG" 2>&1
echo "=== rebench start $(date -Iseconds)"

# Refuse if production llama-swap has a model loaded or memory is tight.
running=$(curl -s -m 5 http://127.0.0.1:4004/running 2>/dev/null || echo '{}')
if grep -q '"model"' <<<"$running"; then
  echo "ABORT: production llama-swap has a model loaded: $running"
  exit 1
fi
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if (( avail < 40 )); then
  echo "ABORT: only ${avail}GB RAM available — box looks busy"
  exit 1
fi

if (( $# >= 2 )); then
  specs=()
  while (( $# >= 2 )); do specs+=("$1 $2"); shift 2; done
else
  specs=(
    "qwen3.6-27b llamacpp-rocm"
    "qwen3.6-27b llamacpp-vulkan"
    "qwen3.5-27b-awq vllm"
  )
fi

fail=0
for spec in "${specs[@]}"; do
  set -- $spec
  echo "--- bench $1/$2 $(date -Iseconds), ${avail}GB free"
  if ! ./scripts/bench.sh "$1" "$2"; then
    echo "BENCH FAILED: $1/$2 — continuing with next"
    fail=1
    # belt and braces: make sure nothing is left running
    ./scripts/launch.sh "$1" "$2" down >/dev/null 2>&1 || true
  fi
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
done

echo "=== rebench done $(date -Iseconds), exit=$fail"
echo "Results in models/*/results/ — NOT committed; review and commit in the morning."
exit "$fail"
