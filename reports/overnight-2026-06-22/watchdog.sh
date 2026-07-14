#!/usr/bin/env bash
# Overnight watchdog — detached, survives Claude death.
# (1) prevent GLOBAL OOM by killing ONLY the spec-decode experiment (never homelab),
# (2) keep the always-on flm NPU service alive via BOTH systemctl AND http-reachability,
# (3) disk guard, (4) log.
# Kills ONLY: container 'vllm-specdecode', procs matching 'specdecode' or 'vllm'. Never homelab/flm.
set +e
DIR=/server/ai/strix-halo-club/overnight
LOG="$DIR/watchdog.log"
mkdir -p "$DIR"
if [ -f "$DIR/watchdog.pid" ] && kill -0 "$(cat "$DIR/watchdog.pid" 2>/dev/null)" 2>/dev/null; then
  echo "$(date '+%F %T') watchdog already running ($(cat "$DIR/watchdog.pid")); exiting" >> "$LOG"; exit 0
fi
echo $$ > "$DIR/watchdog.pid"
echo "$(date '+%F %T') ===== watchdog START pid $$ (hardened: flm http-check) =====" >> "$LOG"

KILL_FLOOR_MB=9000; WARN_MB=16000; DEBOUNCE=2
low=0; flmbad=0; hb=0
while true; do
  avail=$(free -m | awk '/Mem:/{print $7}')
  usedp=$(free | awk '/Mem:/{printf "%d",$3/$2*100}')
  sysflm=$(systemctl is-active "${FLM_UNIT:-flm-npu}" 2>/dev/null)
  flmhttp=$(curl -s -m8 -o /dev/null -w '%{http_code}' http://127.0.0.1:${FLM_PORT:-8555}/v1/models 2>/dev/null)
  dG=$(df -BG --output=avail /server 2>/dev/null | tail -1 | tr -dc 0-9)

  # (1) OOM guard (debounced) — kill ONLY the experiment
  if [ "${avail:-99999}" -lt "$KILL_FLOOR_MB" ]; then
    low=$((low+1)); echo "$(date '+%F %T') WARN avail=${avail}MB used=${usedp}% (low $low/$DEBOUNCE)" >> "$LOG"
    if [ "$low" -ge "$DEBOUNCE" ]; then
      echo "$(date '+%F %T') !!! OOM-GUARD -> kill experiment (vllm/specdecode) ONLY" >> "$LOG"
      docker stop -t 5 vllm-specdecode 2>/dev/null; docker rm -f vllm-specdecode 2>/dev/null
      pkill -9 -f 'specdecode' 2>/dev/null; pkill -9 -f '[v]llm' 2>/dev/null
      sleep 3; echo "   post-kill avail=$(free -m|awk '/Mem:/{print $7}')MB" >> "$LOG"
      touch "$DIR/OOM_TRIPPED"; low=0
    fi
  else
    [ "$low" -gt 0 ] && echo "$(date '+%F %T') mem recovered avail=${avail}MB" >> "$LOG"; low=0
  fi

  # (2) cron NPU alive: systemctl active AND http 200
  if [ "$sysflm" != "active" ] || [ "$flmhttp" != "200" ]; then
    flmbad=$((flmbad+1)); echo "$(date '+%F %T') flm degraded active=$sysflm http=$flmhttp (streak $flmbad)" >> "$LOG"
    if [ "$flmbad" -ge 3 ]; then
      echo "$(date '+%F %T') flm DOWN 3x -> restart + 45s cooldown" >> "$LOG"
      sudo -n systemctl restart "${FLM_UNIT:-flm-npu}" 2>/dev/null || systemctl restart "${FLM_UNIT:-flm-npu}" 2>/dev/null
      flmbad=0; sleep 45   # let flm reload qwen3.5:9b before re-checking (avoid restart loop)
    fi
  else
    flmbad=0
  fi

  [ "${dG:-999}" -lt 25 ] && echo "$(date '+%F %T') DISK low /server: ${dG}G" >> "$LOG"
  hb=$((hb+1)); if [ "$hb" -ge 12 ]; then echo "$(date '+%F %T') hb avail=${avail}MB used=${usedp}% flm=$sysflm/$flmhttp disk=${dG}G" >> "$LOG"; hb=0; fi
  sleep 25
done
