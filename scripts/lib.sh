#!/usr/bin/env bash
# Shared helpers for strix-halo-club scripts. Source me; don't execute.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$REPO_ROOT/.env"

c_red()   { printf '\033[31m%s\033[0m\n' "$*"; }
c_green() { printf '\033[32m%s\033[0m\n' "$*"; }
c_yellow(){ printf '\033[33m%s\033[0m\n' "$*"; }

die() { c_red "ERROR: $*" >&2; exit 1; }

require_env_file() {
  [[ -f "$ENV_FILE" ]] || die "Missing $ENV_FILE — run: cp .env.example .env"
}

# load_recipe <model> <variant>
# Sources models/<model>/<variant>.conf and validates required vars.
# Sets: RECIPE_DIR, CONF, and the conf's TYPE/PORT/MODEL_NAME (+ optional
# BASE_PATH, HEALTH_PATH, COMPOSE_FILE, START_CMD, MIN_FREE_GB).
load_recipe() {
  local model="$1" variant="$2"
  RECIPE_DIR="$REPO_ROOT/models/$model"
  CONF="$RECIPE_DIR/$variant.conf"
  [[ -f "$CONF" ]] || die "No such recipe variant: $CONF"
  BASE_PATH="/v1"; HEALTH_PATH="/health"; MIN_FREE_GB=0
  # shellcheck disable=SC1090
  source "$CONF"
  : "${TYPE:?$CONF must set TYPE}" "${PORT:?$CONF must set PORT}" \
    "${MODEL_NAME:?$CONF must set MODEL_NAME}"
  if [[ "$TYPE" == "compose" ]]; then
    COMPOSE_FILE="${COMPOSE_FILE:-$RECIPE_DIR/$variant.yml}"
    [[ -f "$COMPOSE_FILE" ]] || die "Missing compose overlay: $COMPOSE_FILE"
  fi
}

# list_recipes — prints "model variant" for every conf in models/
list_recipes() {
  local conf
  for conf in "$REPO_ROOT"/models/*/*.conf; do
    [[ -e "$conf" ]] || continue
    local model variant
    model="$(basename "$(dirname "$conf")")"
    variant="$(basename "$conf" .conf)"
    printf '%-22s %s\n' "$model" "$variant"
  done
}

# wait_for_health <url> <timeout_seconds>
wait_for_health() {
  local url="$1" timeout="${2:-600}" start
  start=$(date +%s)
  while true; do
    if curl -fsS -m 5 "$url" >/dev/null 2>&1; then return 0; fi
    (( $(date +%s) - start > timeout )) && return 1
    sleep 3
  done
}

# wait_for_health_or_death <url> <timeout_seconds> <pid>
# Like wait_for_health, but returns 2 immediately if the process exits.
wait_for_health_or_death() {
  local url="$1" timeout="$2" pid="$3" start
  start=$(date +%s)
  while true; do
    if curl -fsS -m 5 "$url" >/dev/null 2>&1; then return 0; fi
    kill -0 "$pid" 2>/dev/null || return 2
    (( $(date +%s) - start > timeout )) && return 1
    sleep 3
  done
}

# warn_if_low_memory <min_free_gb> — unified memory box: big models need big free RAM
warn_if_low_memory() {
  local need="$1" avail
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if (( need > 0 && avail < need )); then
    c_yellow "WARNING: ${avail}GB available RAM < ${need}GB recommended for this recipe."
    c_yellow "Another model may be loaded (production llama-swap on :4004?). Unload it first."
  fi
}

# --- measurement discipline -------------------------------------------------
# These exist because this host produced three wrong A/B verdicts in one session
# (2026-07-27), every one of them from comparing numbers whose scatter was larger
# than the difference being claimed. See docs/open-questions.md OQ#16.

# spread_stats <n1> <n2> ... -> "mean sd min max spread cv_pct"
# spread = max-min. cv_pct = 100*sd/mean. Empty input yields all zeros.
spread_stats() {
  python3 -c '
import sys, statistics as st
v=[float(x) for x in sys.argv[1:] if x]
if not v: print("0 0 0 0 0 0"); raise SystemExit
sd=st.stdev(v) if len(v)>1 else 0.0
m=st.mean(v)
print(f"{m:.4f} {sd:.4f} {min(v):.4f} {max(v):.4f} {max(v)-min(v):.4f} {(100*sd/m if m else 0):.2f}")
' "$@"
}

# warn_if_unstable <label> <cv_warn_pct> <n1> <n2> ...
# A high coefficient of variation means the rig is not controlled, so the mean
# is not a quotable point value. Prints a warning; never fails the run.
warn_if_unstable() {
  local label="$1" limit="$2"; shift 2
  local stats mean sd lo hi spread cv
  stats=$(spread_stats "$@") || return 0
  read -r mean sd lo hi spread cv <<<"$stats"
  printf 'stats %s: mean=%.3f sd=%.3f min=%.3f max=%.3f spread=%.3f cv=%.1f%%\n' \
    "$label" "$mean" "$sd" "$lo" "$hi" "$spread" "$cv"
  if awk "BEGIN{exit !($cv > $limit)}"; then
    c_yellow "UNSTABLE: $label cv ${cv}% exceeds ${limit}%. Treat the mean as indicative only;"
    c_yellow "  do not quote it as a point value or compare it against another run."
  fi
}

# ab_verdict_paired <labelA> <labelB> <dA1> <dB1> <dA2> <dB2> ...
# THE GATE for interleaved designs. Takes A,B pairs in cycle order and runs a
# paired t-test on the per-cycle differences, which is the correct statistic
# when arms are measured in matched conditions. Prints per-cycle differences,
# the CI, and a sign test. Conclusive only when the CI excludes zero.
#
# Calibration note: applied to this repo's own 2026-07-27 interleaved run
# (MTP 6.27/8.10/7.63/6.22 vs stock 5.83/6.00/5.71/6.40) it returns
# INCONCLUSIVE: t(3)=1.92 against a critical 3.18, CI (-0.71, +2.85). That run
# was reported at the time as a 1.18x win. It was not one. Four cycles is rarely
# enough when the arms overlap; budget 8 or more.
ab_verdict_paired() {
  local la="$1" lb="$2"; shift 2
  python3 -c '
import sys, statistics as st, math
from math import comb
la,lb=sys.argv[1],sys.argv[2]
v=[float(x) for x in sys.argv[3:]]
if len(v)<4 or len(v)%2:
    print("INCONCLUSIVE: need at least 2 complete cycles"); sys.exit(1)
A=v[0::2]; B=v[1::2]; n=len(A)
d=[a-b for a,b in zip(A,B)]
print("per-cycle differences (%s - %s): %s" % (la,lb,[round(x,3) for x in d]))
m=st.mean(d)
if n<2 or st.pstdev(d)==0 and m==0:
    print("INCONCLUSIVE: no variation"); sys.exit(1)
sd=st.stdev(d) if n>1 else 0.0
se=sd/math.sqrt(n) if sd else 0.0
crit={1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,
      10:2.228,11:2.201,12:2.179,13:2.160,14:2.145,15:2.131}.get(n-1,2.045)
t=(m/se) if se else float("inf")
lo,hi=m-crit*se, m+crit*se
wins=sum(1 for x in d if x>0)
p=min(1.0, sum(comb(n,k) for k in range(max(wins,n-wins),n+1))/2**n*2)
print("mean_diff=%+.3f sd=%.3f se=%.3f t(%d)=%.3f crit=%.3f" % (m,sd,se,n-1,t,crit))
print("95%% CI = (%+.3f, %+.3f)   sign test %d/%d wins, p=%.3f" % (lo,hi,wins,n,p))
if lo>0 or hi<0:
    win,lose=(la,lb) if m>0 else (lb,la)
    print("VERDICT: %s faster than %s (mean diff %+.3f, CI excludes zero)" % (win,lose,m))
    sys.exit(0)
print("INCONCLUSIVE: 95%% CI includes zero. The arms are not distinguishable at")
print("  n=%d cycles. Do NOT pick a winner and do NOT delete anything on this" % n)
print("  basis. Add cycles (8+ is a reasonable target) or reduce per-run noise.")
sys.exit(1)
' "$la" "$lb" "$@"
}

# ab_verdict <labelA> <meanA> <spreadA> <labelB> <meanB> <spreadB>
# THE GATE. Refuses to name a winner when the difference between arms is not
# larger than the noise within them. Prints INCONCLUSIVE and returns 1 so a
# caller can branch. This is deliberately strict: a difference smaller than the
# within-arm spread is not evidence, however tidy the means look.
ab_verdict() {
  local la="$1" ma="$2" sa="$3" lb="$4" mb="$5" sb="$6"
  local diff worst
  diff=$(awk "BEGIN{d=$ma-$mb; print (d<0?-d:d)}")
  worst=$(awk "BEGIN{print ($sa>$sb?$sa:$sb)}")
  printf 'verdict input: %s mean=%.3f spread=%.3f | %s mean=%.3f spread=%.3f | diff=%.3f worst_spread=%.3f\n' \
    "$la" "$ma" "$sa" "$lb" "$mb" "$sb" "$diff" "$worst"
  if awk "BEGIN{exit !($diff > $worst)}"; then
    if awk "BEGIN{exit !($ma > $mb)}"; then
      c_green "VERDICT: $la faster than $lb ($(awk "BEGIN{printf \"%.2f\", $ma/$mb}")x)"
    else
      c_green "VERDICT: $lb faster than $la ($(awk "BEGIN{printf \"%.2f\", $mb/$ma}")x)"
    fi
    return 0
  fi
  c_yellow "INCONCLUSIVE: difference ($diff) does not exceed within-arm spread ($worst)."
  c_yellow "  These arms are indistinguishable at this sample size. Do NOT pick a winner,"
  c_yellow "  and do NOT delete anything on this basis. Add cycles or reduce noise"
  c_yellow "  (interleave arms, cool between runs, check for a resident model)."
  return 1
}

compose() {
  docker compose --env-file "$ENV_FILE" "$@"
}
