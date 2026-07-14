#!/bin/bash
# Run MTP head smoke test (needs a venv with transformers >= 5.11 for qwen3_5_moe support)
set -e

export HSA_ENABLE_SDMA=0
export PYTORCH_HIP_ALLOC_CONF="backend:native,expandable_segments:True"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export HF_HUB_ENABLE_HF_TRANSFER=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Needs a venv with ROCm PyTorch >= 2.11 and transformers >= 5.12 (CPU-only torch will not work)
PYTHON="${PYTHON:-/path/to/rocm-venv/bin/python3}"

echo "Python: $PYTHON"
$PYTHON --version

exec $PYTHON "$SCRIPT_DIR/train_mtp_head.py" \
  --smoke-test \
  --steps 200 \
  --lr 3e-4 \
  --batch-size 1 \
  --grad-accum 4 \
  --seq-len 512 \
  --eval-steps 50 \
  --save-steps 200 \
  --no-fineweb \
  "$@"
