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

compose() {
  docker compose --env-file "$ENV_FILE" "$@"
}
