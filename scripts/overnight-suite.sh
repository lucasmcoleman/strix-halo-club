#!/usr/bin/env bash
# Unattended overnight validation suite (2026-06-13 program). Logs to .run/.
#
# Program:
#  1. Clean rebench of qwen3.6-27b on rocm + vulkan (2026-06-11 numbers were
#     taken under interactive load — provisional)
#  2. OQ#3 speed side: same two benches with KV q8_0 (-ctk/-ctv q8_0; default
#     llama-bench KV is f16, which is also how all prior numbers were taken)
#  3. NEW recipe validation: qwen3.6-35b-a3b verify + bench, rocm + vulkan
#  4. vLLM warm-Triton rerun (resolves the 5.6-vs-10 tok/s question)
#  5. OQ#4: vllm-tuned variant (mem-util 0.85, 16K ctx, no enforce-eager)
#     verify + bench
#
# Safety: refuses to run a phase unless the box is idle (production llama-swap
# empty + enough free RAM); waits and retries before skipping a phase. Each
# verify/bench tears down after itself; this script double-checks.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

mkdir -p .run
LOG=".run/overnight-suite-$(date +%Y%m%d-%H%M%S).log"
exec >>"$LOG" 2>&1
echo "=== overnight suite start $(date -Iseconds)"

FAIL=0

idle_or_skip() {
  # wait up to 3x5min for the box to be idle; return 1 (skip phase) if never
  local need_gb="$1" tries=3
  while (( tries-- )); do
    local running avail
    running=$(curl -s -m 5 http://127.0.0.1:4004/running 2>/dev/null || echo '{}')
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if ! grep -q '"model"' <<<"$running" && (( avail >= need_gb )); then return 0; fi
    echo "  busy (running=$running avail=${avail}GB < ${need_gb}GB) — waiting 5min ($tries left)"
    sleep 300
  done
  return 1
}

phase() {
  local need_gb="$1"; shift
  echo "--- phase: $* [$(date -Iseconds)]"
  if ! idle_or_skip "$need_gb"; then
    echo "  SKIPPED (box never went idle): $*"
    FAIL=1
    return
  fi
  if ! "$@"; then
    echo "  FAILED: $*"
    FAIL=1
  fi
  # belt and braces: nothing of ours may stay up between phases
  docker ps --format '{{.Names}}' | grep '^shc-' | while read -r c; do
    echo "  WARNING: $c still up after phase — stopping"
    docker stop "$c" >/dev/null 2>&1 || true
  done
}

bench_kvq8() {
  BENCH_TAG=kvq8 BENCH_EXTRA_ARGS="-ctk q8_0 -ctv q8_0" ./scripts/bench.sh "$1" "$2"
}

# 1. clean rebench (KV f16 default — comparable with prior runs)
phase 30 ./scripts/bench.sh qwen3.6-27b llamacpp-rocm
phase 30 ./scripts/bench.sh qwen3.6-27b llamacpp-vulkan

# 2. OQ#3 KV q8_0 speed side
phase 30 bench_kvq8 qwen3.6-27b llamacpp-rocm
phase 30 bench_kvq8 qwen3.6-27b llamacpp-vulkan

# 3. 35B-A3B recipe validation
phase 35 ./scripts/verify.sh qwen3.6-35b-a3b llamacpp-rocm
phase 35 ./scripts/bench.sh  qwen3.6-35b-a3b llamacpp-rocm
phase 35 ./scripts/verify.sh qwen3.6-35b-a3b llamacpp-vulkan
phase 35 ./scripts/bench.sh  qwen3.6-35b-a3b llamacpp-vulkan

# 4. vLLM warm-Triton rerun
phase 35 ./scripts/bench.sh qwen3.5-27b-awq vllm

# 5. OQ#4 tuned vLLM variant
phase 40 ./scripts/verify.sh qwen3.5-27b-awq vllm-tuned
phase 40 ./scripts/bench.sh  qwen3.5-27b-awq vllm-tuned

echo "=== overnight suite done $(date -Iseconds) exit=$FAIL"
echo "Results in models/*/results/ — NOT committed; review in the morning."
exit "$FAIL"
