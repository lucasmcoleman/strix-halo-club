#!/usr/bin/env bash
# launch.sh [<model> <variant>] [up|down|status]   (default action: up)
# No args: list available recipes.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

if (( $# < 2 )); then
  echo "Usage: launch.sh <model> <variant> [up|down|status]"
  echo; echo "Available recipes:"; list_recipes; exit 0
fi

MODEL="$1"; VARIANT="$2"; ACTION="${3:-up}"
require_env_file
load_recipe "$MODEL" "$VARIANT"
PIDFILE="$REPO_ROOT/.run/$MODEL-$VARIANT.pid"
URL="http://127.0.0.1:${PORT}${HEALTH_PATH}"

case "$TYPE:$ACTION" in
  compose:up)
    warn_if_low_memory "$MIN_FREE_GB"
    compose -f "$COMPOSE_FILE" up -d
    echo "Waiting for health at $URL ..."
    wait_for_health "$URL" 900 || { compose -f "$COMPOSE_FILE" logs --tail 50; die "never became healthy"; }
    c_green "UP: $MODEL/$VARIANT on :$PORT"
    ;;
  compose:down)
    compose -f "$COMPOSE_FILE" down
    c_green "DOWN: $MODEL/$VARIANT"
    ;;
  compose:status)
    compose -f "$COMPOSE_FILE" ps
    ;;
  native:up)
    warn_if_low_memory "$MIN_FREE_GB"
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      c_yellow "already running (pid $(cat "$PIDFILE"))"
    else
      mkdir -p "$REPO_ROOT/.run"
      nohup "${START_CMD[@]}" >"$REPO_ROOT/.run/$MODEL-$VARIANT.log" 2>&1 &
      echo $! > "$PIDFILE"
    fi
    echo "Waiting for health at $URL (large models load slowly) ..."
    wait_for_health_or_death "$URL" 900 "$(cat "$PIDFILE")" || {
      rc=$?
      tail -50 "$REPO_ROOT/.run/$MODEL-$VARIANT.log"
      (( rc == 2 )) && { rm -f "$PIDFILE"; die "process died during startup (log above)"; }
      die "never became healthy"
    }
    c_green "UP: $MODEL/$VARIANT on :$PORT (pid $(cat "$PIDFILE"))"
    ;;
  native:down)
    [[ -f "$PIDFILE" ]] || die "no pidfile — not started by launch.sh?"
    NATIVE_PID=$(cat "$PIDFILE")
    kill "$NATIVE_PID" 2>/dev/null || c_yellow "process already gone (stale pidfile)"
    # Large models (ds4: 81GB) take seconds to tear down after SIGTERM — wait so
    # callers can trust the port/memory are actually free when we return.
    for _ in $(seq 1 30); do
      kill -0 "$NATIVE_PID" 2>/dev/null || break
      sleep 1
    done
    kill -0 "$NATIVE_PID" 2>/dev/null && c_yellow "still shutting down after 30s (pid $NATIVE_PID)"
    rm -f "$PIDFILE"
    c_green "DOWN: $MODEL/$VARIANT"
    ;;
  native:status)
    if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "running (pid $(cat "$PIDFILE"))"
    else echo "stopped"; fi
    ;;
  external:up|external:status)
    wait_for_health "$URL" 10 \
      && c_green "external service healthy on :$PORT" \
      || die "external service not responding at $URL (check: systemctl status lemonade-server)"
    ;;
  external:down)
    c_yellow "external service — lifecycle owned by systemd, nothing to do"
    ;;
  *) die "unsupported: TYPE=$TYPE ACTION=$ACTION" ;;
esac
