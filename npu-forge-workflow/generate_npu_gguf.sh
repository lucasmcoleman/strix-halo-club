#!/usr/bin/env bash
# generate_npu_gguf.sh — Linux half of the NPU-Forge hybrid workflow
#
# Converts a model (HF repo ID, local safetensors dir, or Foundry merged-output dir)
# into a Q4_K_M GGUF ready for Windows-side Q4NX conversion onto the AMD XDNA NPU.
#
# Usage:
#   ./generate_npu_gguf.sh <MODEL_SOURCE> <OUTPUT_NAME> [TIMESTAMP]
#
# MODEL_SOURCE:
#   - HF repo ID:         "Qwen/Qwen2.5-0.5B"
#   - Local safetensors:  "/path/to/model_dir"
#   - Foundry merged:     "/path/to/foundry/output/merged_model"
#
# OUTPUT_NAME:
#   Base name for output files, e.g. "my-qwen-finetune"
#   Outputs: <OUTPUT_NAME>.Q4_K_M.gguf + <OUTPUT_NAME>.manifest.json
#
# TIMESTAMP (optional):
#   ISO-8601 string for the manifest (default: "2026-01-01T00:00:00Z")
#   Pass a fixed string for reproducible manifests.
#
# Idempotent: re-running skips stages whose outputs already exist.
# Verbose: every command is printed before execution.
#
# Environment variable overrides (all optional):
#   LLAMA_CPP_DIR       path to llama.cpp checkout (must contain convert_hf_to_gguf.py)
#   LLAMA_QUANTIZE      path to llama-quantize binary
#   PYTHON_BIN          Python interpreter for convert_hf_to_gguf.py (needs transformers)
#   HF_DOWNLOAD_PYTHON  Python interpreter with huggingface_hub (for HF repo download)
#   WORK_DIR            scratch dir for intermediate files (default: /tmp/npu-forge-work)
#   OUTPUT_DIR          where to write final GGUF + manifest (default: current dir)
#   ARCH_HINT           force family for create_converter: llama3|qwen2|gemma3|phi4|qwen3|…
#                       (empty = autodetect; usually fine to leave blank)

set -euo pipefail

# ── Colour helpers ──────────────────────────────────────────────────────────
RED='\033[0;31m'; GRN='\033[0;32m'; YLW='\033[1;33m'; CYN='\033[0;36m'; RST='\033[0m'
info()  { echo -e "${CYN}[INFO]${RST}  $*"; }
ok()    { echo -e "${GRN}[OK]${RST}    $*"; }
warn()  { echo -e "${YLW}[WARN]${RST}  $*"; }
die()   { echo -e "${RED}[FAIL]${RST}  $*" >&2; exit 1; }
run()   { echo -e "${YLW}[RUN]${RST}   $*"; "$@"; }

# ── Arguments ───────────────────────────────────────────────────────────────
MODEL_SOURCE="${1:-}"
OUTPUT_NAME="${2:-}"
MANIFEST_TIMESTAMP="${3:-2026-01-01T00:00:00Z}"

[[ -z "$MODEL_SOURCE" || -z "$OUTPUT_NAME" ]] && {
  echo "Usage: $0 <MODEL_SOURCE> <OUTPUT_NAME> [TIMESTAMP]"
  echo "  MODEL_SOURCE: HF repo ID, local safetensors dir, or Foundry merged_model dir"
  echo "  OUTPUT_NAME:  base name, e.g. my-qwen-finetune"
  exit 1
}

# ── Defaults (override via env) ─────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-/tmp/npu-forge-work/${OUTPUT_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-$(pwd)}"
ARCH_HINT="${ARCH_HINT:-}"

# Known llama.cpp locations in priority order
_LLAMA_CANDIDATES=(
  "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/engines/rocmfp4-llama-src"
  /server/ai/llama.cpp
  "${HOME}/llama.cpp"
  /opt/llama.cpp
)
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-}"
LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-}"

# Known Python envs with transformers (for convert_hf_to_gguf.py)
_PY_CANDIDATES=(
  python3
)
PYTHON_BIN="${PYTHON_BIN:-}"

# Python env with huggingface_hub (for HF download)
_HF_PY_CANDIDATES=(
  python3
)
HF_DOWNLOAD_PYTHON="${HF_DOWNLOAD_PYTHON:-}"

# ── Step 0: Resolve tools ───────────────────────────────────────────────────
echo ""
info "=== NPU-Forge: Linux GGUF Generator ==="
info "Source      : $MODEL_SOURCE"
info "Output name : $OUTPUT_NAME"
info "Work dir    : $WORK_DIR"
info "Output dir  : $OUTPUT_DIR"
echo ""

# Find llama.cpp dir
if [[ -z "$LLAMA_CPP_DIR" ]]; then
  for d in "${_LLAMA_CANDIDATES[@]}"; do
    if [[ -f "$d/convert_hf_to_gguf.py" ]]; then
      LLAMA_CPP_DIR="$d"
      break
    fi
  done
fi
[[ -z "$LLAMA_CPP_DIR" ]] && die "Cannot find llama.cpp checkout with convert_hf_to_gguf.py. Set LLAMA_CPP_DIR."
ok "llama.cpp dir: $LLAMA_CPP_DIR"

# Find llama-quantize binary
if [[ -z "$LLAMA_QUANTIZE" ]]; then
  for candidate in \
    "$LLAMA_CPP_DIR/build-strix-rocmfp4/bin/llama-quantize" \
    "$LLAMA_CPP_DIR/build/bin/llama-quantize" \
    "$LLAMA_CPP_DIR/build/llama-quantize" \
    "$(command -v llama-quantize 2>/dev/null || true)"
  do
    if [[ -x "$candidate" ]]; then
      LLAMA_QUANTIZE="$candidate"
      break
    fi
  done
fi
[[ -z "$LLAMA_QUANTIZE" ]] && die "Cannot find llama-quantize binary. Set LLAMA_QUANTIZE or build llama.cpp."
ok "llama-quantize: $LLAMA_QUANTIZE"

# Find Python with transformers
if [[ -z "$PYTHON_BIN" ]]; then
  for py in "${_PY_CANDIDATES[@]}"; do
    if "$py" -c "import transformers" 2>/dev/null; then
      PYTHON_BIN="$py"
      break
    fi
  done
fi
[[ -z "$PYTHON_BIN" ]] && die "Cannot find Python with 'transformers' installed. Set PYTHON_BIN."
ok "Python (transformers): $PYTHON_BIN"

# Find Python with huggingface_hub
if [[ -z "$HF_DOWNLOAD_PYTHON" ]]; then
  for py in "${_HF_PY_CANDIDATES[@]}"; do
    if "$py" -c "import huggingface_hub" 2>/dev/null; then
      HF_DOWNLOAD_PYTHON="$py"
      break
    fi
  done
fi
[[ -z "$HF_DOWNLOAD_PYTHON" ]] && warn "No Python with huggingface_hub found — HF repo download will fail. Set HF_DOWNLOAD_PYTHON."

echo ""
mkdir -p "$WORK_DIR" "$OUTPUT_DIR"
LOCAL_MODEL_DIR="$WORK_DIR/source_model"
F16_GGUF="$WORK_DIR/${OUTPUT_NAME}.f16.gguf"
Q4_GGUF="${OUTPUT_DIR}/${OUTPUT_NAME}.Q4_K_M.gguf"
MANIFEST="${OUTPUT_DIR}/${OUTPUT_NAME}.manifest.json"

# ── Step 1: Obtain local safetensors dir ────────────────────────────────────
info "=== Step 1: Resolve model source ==="
if [[ -d "$MODEL_SOURCE" ]]; then
  # Local dir — use directly
  if [[ -f "$MODEL_SOURCE/config.json" ]]; then
    ok "Using local model dir: $MODEL_SOURCE"
    LOCAL_MODEL_DIR="$MODEL_SOURCE"
  else
    die "Directory '$MODEL_SOURCE' exists but has no config.json — is it a valid HF model dir?"
  fi
else
  # Treat as HF repo ID
  [[ -z "$HF_DOWNLOAD_PYTHON" ]] && die "HF repo download requested but no Python with huggingface_hub. Set HF_DOWNLOAD_PYTHON."
  if [[ -d "$LOCAL_MODEL_DIR" && -f "$LOCAL_MODEL_DIR/config.json" ]]; then
    ok "HF model already downloaded at $LOCAL_MODEL_DIR — skipping download"
  else
    info "Downloading HF repo: $MODEL_SOURCE"
    run "$HF_DOWNLOAD_PYTHON" -c "
from huggingface_hub import snapshot_download
import sys
path = snapshot_download(
    repo_id='${MODEL_SOURCE}',
    local_dir='${LOCAL_MODEL_DIR}',
    ignore_patterns=['*.pt', '*.bin', '*.msgpack', 'flax_model*', 'tf_model*', 'rust_model*']
)
print('Downloaded to:', path, file=sys.stderr)
"
    ok "Download complete: $LOCAL_MODEL_DIR"
  fi
fi

# Detect architecture from config.json
ARCH_DETECTED=$(python3 -c "
import json, sys
try:
    c = json.load(open('${LOCAL_MODEL_DIR}/config.json'))
    print(c.get('model_type', 'unknown'))
except Exception as e:
    print('unknown')
" 2>/dev/null || echo "unknown")
info "Detected model_type: $ARCH_DETECTED"

# Warn on unsupported archs
case "$ARCH_DETECTED" in
  llama|mistral|qwen2|qwen3|gemma|gemma2|gemma3|phi|phi3|phi4)
    ok "Architecture '$ARCH_DETECTED' is supported by llama.cpp and FLM_Q4NX_Converter" ;;
  *)
    warn "Architecture '$ARCH_DETECTED' may not be supported. Check FLM_Q4NX_Converter/configs/. Proceeding anyway." ;;
esac

# ── Step 2: HF safetensors → f16 GGUF ───────────────────────────────────────
info ""
info "=== Step 2: Convert to f16 GGUF ==="
if [[ -f "$F16_GGUF" ]]; then
  ok "f16 GGUF already exists — skipping: $F16_GGUF"
else
  info "Running convert_hf_to_gguf.py (output type: f16)"
  run "$PYTHON_BIN" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
    "$LOCAL_MODEL_DIR" \
    --outfile "$F16_GGUF" \
    --outtype f16
  [[ -f "$F16_GGUF" ]] || die "f16 GGUF not produced at $F16_GGUF"
  ok "f16 GGUF: $F16_GGUF ($(du -h "$F16_GGUF" | cut -f1))"
fi

# ── Step 3: f16 GGUF → Q4_K_M ──────────────────────────────────────────────
info ""
info "=== Step 3: Quantize to Q4_K_M ==="
if [[ -f "$Q4_GGUF" ]]; then
  ok "Q4_K_M GGUF already exists — skipping: $Q4_GGUF"
else
  info "CRITICAL: Q4_K_M is the ONLY format accepted by FLM_Q4NX_Converter"
  info "  Q8_0 → repetition garbage on NPU after double-quantization"
  info "  f16  → 'not enough values to unpack' error in converter"
  NTHREADS="$(nproc)"
  run "$LLAMA_QUANTIZE" "$F16_GGUF" "$Q4_GGUF" Q4_K_M "$NTHREADS"
  [[ -f "$Q4_GGUF" ]] || die "Q4_K_M GGUF not produced at $Q4_GGUF"
  ok "Q4_K_M GGUF: $Q4_GGUF ($(du -h "$Q4_GGUF" | cut -f1))"
fi

# ── Step 4: Compute SHA256 and write manifest ────────────────────────────────
info ""
info "=== Step 4: Write manifest ==="
SHA256=$(sha256sum "$Q4_GGUF" | awk '{print $1}')
GGUF_SIZE=$(stat -c%s "$Q4_GGUF")
TOKENIZER_HASH=""
if [[ -f "$LOCAL_MODEL_DIR/tokenizer.json" ]]; then
  TOKENIZER_HASH=$(sha256sum "$LOCAL_MODEL_DIR/tokenizer.json" | awk '{print $1}')
fi

python3 -c "
import json, sys
manifest = {
    'name': '${OUTPUT_NAME}',
    'source': '${MODEL_SOURCE}',
    'arch': '${ARCH_DETECTED}',
    'arch_hint': '${ARCH_HINT}',
    'quant': 'Q4_K_M',
    'gguf_file': '${OUTPUT_NAME}.Q4_K_M.gguf',
    'gguf_sha256': '${SHA256}',
    'gguf_size_bytes': ${GGUF_SIZE},
    'tokenizer_json_sha256': '${TOKENIZER_HASH}',
    'timestamp': '${MANIFEST_TIMESTAMP}',
    'llama_cpp_dir': '${LLAMA_CPP_DIR}',
    'notes': [
        'Ready for FLM_Q4NX_Converter on Windows (or Linux)',
        'Run convert_q4nx.py from the FLM_Q4NX_Converter repo root',
        'Place output dir in ~/.config/flm/models/<Name>-NPU2/ on Linux, or use flm register on Windows'
    ]
}
with open('${MANIFEST}', 'w') as f:
    json.dump(manifest, f, indent=2)
print(json.dumps(manifest, indent=2))
"
ok "Manifest: $MANIFEST"

# ── Step 5: Print next steps ─────────────────────────────────────────────────
echo ""
echo -e "${GRN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RST}"
echo -e "${GRN}  DONE. Q4_K_M GGUF generated successfully.${RST}"
echo -e "${GRN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RST}"
echo ""
echo "  Output files:"
echo "    $Q4_GGUF"
echo "    $MANIFEST"
echo ""
echo -e "${CYN}  NEXT STEPS — run these in order:${RST}"
echo ""
echo "  1) Copy GGUF to your Windows machine:"
echo -e "     ${YLW}scp '${Q4_GGUF}' YourUser@windows-pc:C:/Users/YourUser/npu-forge/${OUTPUT_NAME}.Q4_K_M.gguf${RST}"
echo ""
echo "  2) On Windows — run the Q4NX conversion (from FLM_Q4NX_Converter repo root):"
echo -e "     ${YLW}python convert_q4nx.py '${OUTPUT_NAME}.Q4_K_M.gguf' '${OUTPUT_NAME}-NPU2'${RST}"
echo "     (See WINDOWS_EXPORT.md in the npu-forge-workflow dir for full details)"
echo ""
echo "  3) After conversion — copy the NPU2 dir back to Linux:"
echo -e "     ${YLW}scp -r YourUser@windows-pc:C:/Users/YourUser/npu-forge/${OUTPUT_NAME}-NPU2 ~/.config/flm/models/${RST}"
echo ""
echo "  4) Register with flm on Linux:"
echo -e "     ${YLW}sudo python3 npu-forge-workflow/register_flm_model.py '${OUTPUT_NAME}-NPU2' ~/.config/flm/models/${OUTPUT_NAME}-NPU2${RST}"
echo ""
echo "  5) Run on NPU:"
echo -e "     ${YLW}flm run ${OUTPUT_NAME}-npu2:default${RST}"
echo "     (See README.md for flm list / flm serve variants)"
echo ""
if [[ -n "$ARCH_HINT" ]]; then
  echo "  NOTE: ARCH_HINT='$ARCH_HINT' was set — pass the same to convert_q4nx.py if autodetect fails."
fi
echo ""
