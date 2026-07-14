#!/usr/bin/env bash
# finetune_then_generate.sh — Foundry fine-tune → merge → Q4_K_M GGUF for NPU
#
# This is a DOCUMENTATION WRAPPER. It shows the exact commands for the full
# pipeline: fine-tune with Foundry → export/merge LoRA → generate Q4_K_M GGUF.
# It does NOT run a real fine-tune (that takes hours). Run with --dry-run to
# print all commands, or remove --dry-run to actually execute each stage.
#
# Usage:
#   ./finetune_then_generate.sh [OPTIONS]
#
# Options:
#   --base-model   HF model ID or local path (required)
#                  e.g. "Qwen/Qwen2.5-7B-Instruct"
#   --dataset      Local JSONL file or HF dataset ID (required)
#                  e.g. "./data/my_finetune.jsonl"
#   --output-dir   Foundry output root (default: ./foundry-output)
#   --name         Short name for the final GGUF (default: derived from base-model)
#   --foundry-dir  Path to Foundry checkout (default: $FOUNDRY_DIR or /path/to/Foundry)
#   --dry-run      Print commands without executing (default: ON for safety)
#   --execute      Actually run the pipeline (removes dry-run safety)
#   --skip-train   Skip fine-tuning (use existing merged_model in output-dir)
#   --timestamp    Fixed ISO timestamp for manifest (default: 2026-01-01T00:00:00Z)
#
# REQUIREMENTS:
#   - A Foundry-style trainer checkout (set --foundry-dir or $FOUNDRY_DIR)
#   - Python env with unsloth/peft/trl/transformers for fine-tuning
#   - generate_npu_gguf.sh (in the same dir as this script)
#   - ~30GB RAM available for 7B model training
#
# DATASET FORMAT (JSONL, one example per line):
#   {"messages": [
#     {"role": "system", "content": "You are a helpful assistant."},
#     {"role": "user", "content": "What is the capital of France?"},
#     {"role": "assistant", "content": "Paris."}
#   ]}
#

set -euo pipefail

RED='\033[0;31m'; GRN='\033[0;32m'; YLW='\033[1;33m'; CYN='\033[0;36m'; RST='\033[0m'
info()  { echo -e "${CYN}[INFO]${RST}  $*"; }
ok()    { echo -e "${GRN}[OK]${RST}    $*"; }
warn()  { echo -e "${YLW}[WARN]${RST}  $*"; }
die()   { echo -e "${RED}[FAIL]${RST}  $*" >&2; exit 1; }

# ── Defaults ─────────────────────────────────────────────────────────────────
BASE_MODEL=""
DATASET=""
OUTPUT_DIR="./foundry-output"
NAME=""
FOUNDRY_DIR="${FOUNDRY_DIR:-/path/to/Foundry}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN=true
SKIP_TRAIN=false
TIMESTAMP="${TIMESTAMP:-2026-01-01T00:00:00Z}"

# ── Argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-model)  BASE_MODEL="$2"; shift 2 ;;
    --dataset)     DATASET="$2"; shift 2 ;;
    --output-dir)  OUTPUT_DIR="$2"; shift 2 ;;
    --name)        NAME="$2"; shift 2 ;;
    --foundry-dir) FOUNDRY_DIR="$2"; shift 2 ;;
    --dry-run)     DRY_RUN=true; shift ;;
    --execute)     DRY_RUN=false; shift ;;
    --skip-train)  SKIP_TRAIN=true; shift ;;
    --timestamp)   TIMESTAMP="$2"; shift 2 ;;
    --help|-h)
      grep "^#" "$0" | grep -v "^#!/" | sed 's/^# \?//'
      exit 0 ;;
    *) die "Unknown argument: $1. Run with --help." ;;
  esac
done

[[ -z "$BASE_MODEL" ]] && die "Required: --base-model <HF_ID_or_path>"
[[ -z "$DATASET" ]]    && die "Required: --dataset <path_or_HF_ID>"

# Derive name from base model if not set
if [[ -z "$NAME" ]]; then
  NAME="${BASE_MODEL##*/}"     # strip org prefix
  NAME="${NAME//\//-}"         # replace slashes
  NAME="${NAME,,}"             # lowercase
  NAME="ft-${NAME}"
fi

OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"
MERGED_MODEL_DIR="${OUTPUT_DIR}/merged_model"
LORA_DIR="${OUTPUT_DIR}/lora_adapters"

echo ""
info "=== NPU-Forge: Foundry Fine-tune → GGUF Pipeline ==="
info "Base model  : $BASE_MODEL"
info "Dataset     : $DATASET"
info "Name        : $NAME"
info "Output dir  : $OUTPUT_DIR"
info "Foundry dir : $FOUNDRY_DIR"
info "Dry run     : $DRY_RUN"
info "Skip train  : $SKIP_TRAIN"
echo ""

[[ -d "$FOUNDRY_DIR" ]] || die "Foundry not found at $FOUNDRY_DIR. Set --foundry-dir."

_run() {
  if [[ "$DRY_RUN" == "true" ]]; then
    echo -e "${YLW}[DRY-RUN]${RST} $*"
  else
    echo -e "${YLW}[RUN]${RST}   $*"
    "$@"
  fi
}

_run_shell() {
  if [[ "$DRY_RUN" == "true" ]]; then
    echo -e "${YLW}[DRY-RUN]${RST} $1"
  else
    echo -e "${YLW}[RUN]${RST}   $1"
    eval "$1"
  fi
}

# ── Step 1: Activate Foundry env ─────────────────────────────────────────────
info "=== Step 1: Foundry environment ==="
if [[ -f "$FOUNDRY_DIR/activate.sh" ]]; then
  info "Source: $FOUNDRY_DIR/activate.sh"
  if [[ "$DRY_RUN" == "false" ]]; then
    # shellcheck source=/dev/null
    source "$FOUNDRY_DIR/activate.sh"
  else
    echo -e "${YLW}[DRY-RUN]${RST} source $FOUNDRY_DIR/activate.sh"
  fi
else
  warn "activate.sh not found. Assuming Foundry Python is on PATH."
fi

# ── Step 2: Fine-tune with Foundry ───────────────────────────────────────────
if [[ "$SKIP_TRAIN" == "false" ]]; then
  info ""
  info "=== Step 2: Fine-tune (QLoRA via Foundry) ==="
  warn "This step takes ~30min for a 7B model on Strix Halo. Use --skip-train to skip."
  info "Peak memory: ~30GB for 40B; ~10GB for 7B; ~4GB for 1B."
  info "LoRA defaults: r=32, alpha=64, epochs=3, max_seq=4096"
  echo ""

  _run python3 "$FOUNDRY_DIR/core/pipeline.py" \
    --model "$BASE_MODEL" \
    --dataset "$DATASET" \
    --output-dir "$OUTPUT_DIR" \
    --no-magicquant \
    --no-export   # Export (LoRA merge) is step 3 — we run it separately for clarity
  # NOTE: if you want Foundry to merge in the same run, remove --no-export.
  # The merged model appears at ${OUTPUT_DIR}/merged_model/ automatically.
else
  info "=== Step 2: SKIPPED (--skip-train) ==="
  [[ -d "$MERGED_MODEL_DIR" ]] || \
    warn "merged_model dir not found: $MERGED_MODEL_DIR — ensure prior fine-tune ran first."
fi

# ── Step 3: Merge LoRA → safetensors (if separate) ───────────────────────────
if [[ "$SKIP_TRAIN" == "false" ]]; then
  info ""
  info "=== Step 3: Export / LoRA merge ==="
  if [[ -d "$LORA_DIR" && ! -d "$MERGED_MODEL_DIR" ]]; then
    info "LoRA adapters found at $LORA_DIR — running merge step"
    _run python3 "$FOUNDRY_DIR/core/pipeline.py" \
      --model "$BASE_MODEL" \
      --output-dir "$OUTPUT_DIR" \
      --no-magicquant \
      --skip-preflight
    # pipeline.py re-runs export if merged_model doesn't exist
  elif [[ -d "$MERGED_MODEL_DIR" ]]; then
    ok "merged_model already exists at $MERGED_MODEL_DIR — skipping merge"
  else
    warn "No lora_adapters or merged_model found. Assuming Step 2 produced merged_model."
  fi
fi

# ── Step 4: Generate Q4_K_M GGUF ─────────────────────────────────────────────
info ""
info "=== Step 4: Generate Q4_K_M GGUF for NPU ==="
GGUF_OUTPUT_DIR="${OUTPUT_DIR}/npu-gguf"

# Determine source for GGUF conversion
if [[ -d "$MERGED_MODEL_DIR" ]]; then
  MODEL_SOURCE="$MERGED_MODEL_DIR"
else
  # Foundry fine-tunes produce merged output directly in some configs
  MODEL_SOURCE="$OUTPUT_DIR"
fi
info "GGUF source: $MODEL_SOURCE"

_run_shell "OUTPUT_DIR='${GGUF_OUTPUT_DIR}' \
  '${SCRIPT_DIR}/generate_npu_gguf.sh' \
  '${MODEL_SOURCE}' \
  '${NAME}' \
  '${TIMESTAMP}'"

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo -e "${GRN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RST}"
if [[ "$DRY_RUN" == "true" ]]; then
  echo -e "${YLW}  DRY-RUN complete. No files written.${RST}"
  echo -e "${YLW}  Re-run with --execute to actually run the pipeline.${RST}"
else
  echo -e "${GRN}  Pipeline complete!${RST}"
  echo "  GGUF + manifest: ${GGUF_OUTPUT_DIR}/"
fi
echo ""
echo "  Final output for Windows NPU export:"
if [[ "$DRY_RUN" == "false" && -d "$GGUF_OUTPUT_DIR" ]]; then
  ls "${GGUF_OUTPUT_DIR}/"*.gguf 2>/dev/null || echo "    (gguf not yet generated)"
else
  echo "    ${GGUF_OUTPUT_DIR}/${NAME}.Q4_K_M.gguf"
  echo "    ${GGUF_OUTPUT_DIR}/${NAME}.manifest.json"
fi
echo -e "${GRN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RST}"
echo ""
