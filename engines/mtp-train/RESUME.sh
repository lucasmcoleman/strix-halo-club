#!/usr/bin/env bash
# Canonical resume for the current MTP full run: seq512 / accum4, low-priority,
# auto-resumes from the latest checkpoints/checkpoint-N/train_state.pt.
# Safe to run anytime — no-ops if already running. Does NOT touch checkpoints.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
if ps -eo cmd | grep -q '[t]rain_mtp_head_fullrun'; then
  echo "already running"; ps -eo pid,ni,etime,cmd | grep '[t]rain_mtp_head_fullrun'; exit 0
fi
setsid nohup nice -n 19 ionice -c 3 "${PYTHON:-/path/to/rocm-venv/bin/python3}" train_mtp_head_fullrun.py \
  --steps 8000 --lr 1e-4 --batch-size 1 --grad-accum 4 \
  --seq-len 512 --eval-steps 250 --save-steps 250 \
  --train-articles 20000 --eval-articles 200 \
  >> full_run.log 2>&1 &
echo "resumed PID=$! (low-priority, detached, auto-resumes from latest checkpoint)"
