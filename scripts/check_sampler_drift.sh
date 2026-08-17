#!/usr/bin/env bash
# check_sampler_drift.sh — weekly durability check for sampler.conf declarations
# (sampler-audit 2026-08-17, Part 2c). For every models/*/sampler.conf:
#   1. Re-runs the Part-2b consistency check (declared values vs. what the
#      serve script(s) in that dir actually pass).
#   2. If it declares SAMPLER_SOURCE_URL, re-fetches the card, hashes the
#      sampling-recommendation region, and compares against the stored
#      SAMPLER_CARD_HASH (written in on first run) — a mismatch means the
#      creator changed their recommendation and prints a loud DRIFT line.
# Exit nonzero if any model FAILs or DRIFTs. Read-only against the GPU/host:
# never loads a model, never touches /dev/kfd.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

FAIL=0
CHECKED=0

echo "== sampler drift check: $(date -Is) =="

for conf in "$REPO_ROOT"/models/*/sampler.conf; do
  [[ -e "$conf" ]] || continue
  MODEL_DIR="$(dirname "$conf")"
  CHECKED=$((CHECKED + 1))
  if ! python3 "$REPO_ROOT/scripts/sampler_lib.py" drift "$MODEL_DIR"; then
    FAIL=1
  fi
done

echo "== checked $CHECKED sampler.conf =="
if (( FAIL )); then
  c_red "SAMPLER DRIFT CHECK: FAIL — see DRIFT/FAIL lines above"
else
  c_green "SAMPLER DRIFT CHECK: OK — all declarations consistent, no card drift"
fi
exit "$FAIL"
