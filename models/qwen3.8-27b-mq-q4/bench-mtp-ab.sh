#!/bin/bash
# Clean-window MTP A/B for qwen3.8-27b-mq-q4 (bench-history grade).
# Arms: A=baseline  B=draft-mtp  C=draft-mtp,ngram-mod (tuned per 1vqrt86).
# Interleaved A/B/C per cycle (this box heat-soaks), 5 cycles, canonical
# prompt, served sampler config (temp 1.0 recipe), warm-up discarded.
# Exclusive window: caller MUST have armed a systemd-run llama-swap restore
# backstop BEFORE this script stops llama-swap. Servers are killed with
# SIGTERM and waited on — an abnormal llama-server death leaks GTT (GEM
# incident 2026-07); never SIGKILL here.
set -u
D=/server/ai/strix-halo-club/models/qwen3.8-27b-mq-q4
ENGINE=/server/ai/strix-halo-club/engines/rocmfpx-ling-src/build-ling-strix-vulkan
BIN=$ENGINE/bin/llama-server
MODEL=/server/ai/models/lmcoleman/Qwen3.8-27B-MagicQuant-GGUF/Qwen3.8-27B-Q4_K_M.gguf
PORT=4899
LOG=$D/bench-mtp-ab.log
OUT=$D/bench-mtp-ab-results.jsonl
PROMPT='Write a detailed 1500-word technical explanation of how a database index works, covering B-trees, write amplification, and covering indexes. Do not stop early.'
CYCLES=5
exec >>"$LOG" 2>&1
echo "=== bench-mtp-ab start $(date -Is)"

export HSA_OVERRIDE_GFX_VERSION=11.5.1 LD_LIBRARY_PATH=$ENGINE/bin

# ---- gates -----------------------------------------------------------------
grep -q PIPELINE_STAGE_COMPLETE /server/programming/Foundry/output/NVIDIA-Nemotron-3.5-Lightning-30B-A3B/_stage_1787089552.log \
  || { echo "GATE FAIL: arm-2 campaign not complete"; exit 1; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 30 ] || { echo "GATE FAIL: MemAvailable ${avail}G < 30G"; exit 1; }

# ---- exclusive window ------------------------------------------------------
sudo systemctl stop llama-swap.service || { echo "GATE FAIL: could not stop llama-swap"; exit 1; }
sleep 5
if sudo fuser -v /dev/kfd 2>&1 | grep -q "[0-9]"; then
  echo "GATE FAIL: GPU still held after llama-swap stop:"; sudo fuser -v /dev/kfd 2>&1
  sudo systemctl start llama-swap.service; exit 1
fi

SPEC_A=""
SPEC_B="--spec-type draft-mtp --spec-draft-n-max 2"
SPEC_C="--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 32"

run_arm() {  # $1=arm $2=cycle $3=spec-flags
  local arm=$1 cyc=$2; shift 2
  "$BIN" -m "$MODEL" --host 127.0.0.1 --port $PORT -ngl 999 -c 8192 \
      --flash-attn on --jinja \
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
      --presence-penalty 0.0 --repeat-penalty 1.0 \
      --parallel 1 "$@" >/dev/null 2>&1 &
  local SPID=$!
  local deadline=$(( $(date +%s) + 240 ))
  until curl -sf -m 2 localhost:$PORT/health >/dev/null 2>&1; do
    [ "$(date +%s)" -gt "$deadline" ] && { echo "ARM $arm cyc $cyc: server failed to start"; kill -TERM $SPID 2>/dev/null; wait $SPID 2>/dev/null; return 1; }
    kill -0 $SPID 2>/dev/null || { echo "ARM $arm cyc $cyc: server died on startup"; return 1; }
    sleep 3
  done
  # warm-up (discarded)
  curl -s -m 180 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":128}" >/dev/null
  # measured
  local resp; resp=$(curl -s -m 300 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":512}")
  echo "$resp" | python3 -c "
import json,sys
d=json.load(sys.stdin); t=d.get('timings',{})
print(json.dumps({'arm':'$arm','cycle':$cyc,'gen_tps':t.get('predicted_per_second'),
 'pp_tps':t.get('prompt_per_second'),'draft_n':t.get('draft_n'),
 'draft_acc':t.get('draft_n_accepted'),'toks':d.get('usage',{}).get('completion_tokens')}))" >> "$OUT" \
    || echo "ARM $arm cyc $cyc: bad response: $(echo "$resp" | head -c 200)"
  kill -TERM $SPID 2>/dev/null
  local w=$(( $(date +%s) + 60 ))
  while kill -0 $SPID 2>/dev/null && [ "$(date +%s)" -lt "$w" ]; do sleep 2; done
  kill -0 $SPID 2>/dev/null && echo "WARN: arm $arm server slow to exit (still up after 60s)"
  wait $SPID 2>/dev/null
  return 0
}

for cyc in $(seq 1 $CYCLES); do
  echo "--- cycle $cyc $(date '+%H:%M:%S')"
  run_arm A $cyc $SPEC_A
  sleep 60
  run_arm B $cyc $SPEC_B
  sleep 60
  run_arm C $cyc $SPEC_C
  sleep 60
  sensors 2>/dev/null | grep -i tctl | head -1
done

# ---- restore ---------------------------------------------------------------
sudo systemctl start llama-swap.service && echo "llama-swap restored $(date -Is)"
echo "=== bench-mtp-ab DONE $(date -Is)"
