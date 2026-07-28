#!/usr/bin/env bash
# ab.sh <modelA> <variantA> <modelB> <variantB> [cycles]
#
# Interleaved A/B between two recipes, with the verdict gated on effect size.
#
# WHY THIS EXISTS (docs/open-questions.md OQ#16 and OQ#17): on this host,
# running all of arm A and then all of arm B confounds the arm with the
# machine's thermal state. A sequential A/B of two quants reported 6.21 against
# 6.00; the same pair interleaved with a cooldown reported 7.05 against 5.99.
# Tctl was 89C when the first arm started and 96.8C by the second. Sequential
# comparison on a heat-soaking box measures the box.
#
# Note that NEITHER of those runs actually settled the question: at 4 cycles the
# interleaved result still fails its own paired t-test. Interleaving removes a
# confound; it does not manufacture statistical power. That is what the verdict
# gate at the end is for.
#
# The design:
#   - one run per arm per cycle, alternating which arm leads each cycle, so
#     first-in-cycle advantage cancels
#   - cool to a temperature floor before every server start
#   - warm-up run discarded per arm per cycle
#   - report per-cycle pairs, not just means, so drift stays visible
#   - refuse a verdict when the difference does not exceed within-arm spread
#
# It is deliberately slow. A fast wrong answer here cost a full day.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

(( $# >= 4 )) || die "Usage: ab.sh <modelA> <variantA> <modelB> <variantB> [cycles]"
MA="$1"; VA="$2"; MB="$3"; VB="$4"; CYCLES="${5:-4}"
COOL_TO="${COOL_TO:-70}"          # Tctl floor before each server start
MAX_TOKENS="${AB_MAX_TOKENS:-512}"
PROMPT="${AB_PROMPT:-Write a detailed technical explanation of how a database index works, covering B-trees, write amplification, and covering indexes. Do not stop early.}"
require_env_file

STAMP=$(date +%Y%m%d-%H%M%S)
OUT="$REPO_ROOT/models/$MA/results/$STAMP-ab-${MA}_${VA}-vs-${MB}_${VB}"
mkdir -p "$(dirname "$OUT")"

tctl() { sensors 2>/dev/null | awk '/Tctl/{gsub(/[^0-9.]/,"",$2); print int($2); exit}'; }

cool_down() {
  local t
  for _ in $(seq 1 60); do
    t=$(tctl); [[ -z "$t" ]] && return 0
    (( t <= COOL_TO )) && { echo "  cooled to ${t}C"; return 0; }
    sleep 10
  done
  c_yellow "  still ${t}C after 10min; proceeding (note it in the results)"
}

# one_run <model> <variant> <cycle> -> echoes gen tok/s, or empty on failure
one_run() {
  local model="$1" variant="$2" cyc="$3" port url resp gen
  ( load_recipe "$model" "$variant" ) >/dev/null 2>&1 || die "cannot load $model/$variant"
  load_recipe "$model" "$variant"
  port="$PORT"; url="http://127.0.0.1:$port$BASE_PATH/chat/completions"
  cool_down >&2
  "$REPO_ROOT/scripts/launch.sh" "$model" "$variant" up >/dev/null 2>&1 || {
    c_yellow "  $model/$variant failed to start in cycle $cyc" >&2; echo ""; return 0; }
  # warm-up, discarded
  curl -fsS -m 900 "$url" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":16}" \
    >/dev/null 2>&1 || true
  resp=$(curl -fsS -m 1800 "$url" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$PROMPT")}],\"max_tokens\":$MAX_TOKENS,\"temperature\":0}" 2>/dev/null) || true
  gen=$(printf '%s' "$resp" | python3 -c '
import sys,json
try: d=json.load(sys.stdin)
except Exception: print(""); raise SystemExit
t=d.get("timings") or {}
g=t.get("predicted_per_second")
if g is None:
    u=d.get("usage") or {}
    print("")
else:
    print(f"{g:.4f}")
' 2>/dev/null || echo "")
  echo "$(tctl)" > /tmp/.ab_tctl_$$
  "$REPO_ROOT/scripts/launch.sh" "$model" "$variant" down >/dev/null 2>&1 || true
  sleep 8
  echo "$gen"
}

echo "Interleaved A/B: $MA/$VA vs $MB/$VB, $CYCLES cycles, cooldown to ${COOL_TO}C"
echo "cycle,arm,model,variant,gen_tok_per_sec,tctl_end" > "$OUT.csv"
A_VALS=(); B_VALS=()

for c in $(seq 1 "$CYCLES"); do
  echo "== cycle $c =="
  if (( c % 2 == 1 )); then order=("A" "B"); else order=("B" "A"); fi
  for arm in "${order[@]}"; do
    if [[ "$arm" == "A" ]]; then m="$MA"; v="$VA"; else m="$MB"; v="$VB"; fi
    echo "  -- cycle $c arm $arm ($m/$v)"
    g=$(one_run "$m" "$v" "$c")
    t=$(cat /tmp/.ab_tctl_$$ 2>/dev/null || echo "")
    if [[ -n "$g" ]]; then
      echo "     gen=${g} tok/s (Tctl_end=${t}C)"
      echo "$c,$arm,$m,$v,$g,$t" >> "$OUT.csv"
      if [[ "$arm" == "A" ]]; then A_VALS+=("$g"); else B_VALS+=("$g"); fi
    else
      echo "     FAILED (no timings); recorded as a gap"
      echo "$c,$arm,$m,$v,,$t" >> "$OUT.csv"
    fi
  done
done
rm -f /tmp/.ab_tctl_$$

echo
echo "== per-cycle pairs (drift is visible here, means can hide it) =="
python3 - "$OUT.csv" <<'PY'
import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])))
by={}
for r in rows:
    if r["gen_tok_per_sec"]:
        by.setdefault(r["cycle"],{})[r["arm"]]=float(r["gen_tok_per_sec"])
for c in sorted(by,key=int):
    a=by[c].get("A"); b=by[c].get("B")
    if a and b:
        d=(a-b)/b*100
        print(f"  cycle {c}: A={a:.2f}  B={b:.2f}  A is {d:+.1f}%")
PY

echo
STATS_A=$(spread_stats "${A_VALS[@]:-}")
STATS_B=$(spread_stats "${B_VALS[@]:-}")
read -r MEAN_A SD_A _ _ SPREAD_A CV_A <<<"$STATS_A"
read -r MEAN_B SD_B _ _ SPREAD_B CV_B <<<"$STATS_B"
warn_if_unstable "$MA/$VA" 10 "${A_VALS[@]:-}"
warn_if_unstable "$MB/$VB" 10 "${B_VALS[@]:-}"
echo
# Paired test on per-cycle differences: the correct statistic for an interleaved
# design, and more sensitive than comparing unpaired spreads. Only cycles where
# BOTH arms produced a number are usable.
PAIRS=()
while IFS=, read -r cyc arm _m _v gen _t; do
  [[ "$cyc" == "cycle" || -z "$gen" ]] && continue
  PAIRS+=("$cyc:$arm:$gen")
done < "$OUT.csv"
FLAT=()
for c in $(seq 1 "$CYCLES"); do
  a=""; b=""
  for p in "${PAIRS[@]}"; do
    IFS=: read -r pc pa pg <<<"$p"
    [[ "$pc" == "$c" && "$pa" == "A" ]] && a="$pg"
    [[ "$pc" == "$c" && "$pa" == "B" ]] && b="$pg"
  done
  [[ -n "$a" && -n "$b" ]] && FLAT+=("$a" "$b")
done
set +e
ab_verdict_paired "$MA/$VA" "$MB/$VB" "${FLAT[@]}"
VERDICT_RC=$?
set -e

{
  echo "date: $(date -Iseconds)"
  echo "a: $MA/$VA  b: $MB/$VB  cycles: $CYCLES  cooldown_to: ${COOL_TO}C"
  echo "design: interleaved, alternating lead arm, warm-up discarded per run"
  echo "a_mean: $MEAN_A  a_sd: $SD_A  a_spread: $SPREAD_A  a_cv_pct: $CV_A"
  echo "b_mean: $MEAN_B  b_sd: $SD_B  b_spread: $SPREAD_B  b_cv_pct: $CV_B"
  echo "verdict: $( ((VERDICT_RC==0)) && echo conclusive || echo INCONCLUSIVE )"
  echo "kernel: $(uname -r)"
  echo "ram_total_gb: $(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)"
} > "$OUT.meta"

c_green "Results: $OUT.csv (+ .meta)"
exit 0
