#!/usr/bin/env bash
# verify.sh <model> <variant> — smoke test: launch, chat completion, clean shutdown.
# Exit 0 = recipe verified. Leaves external services running (systemd owns them).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

(( $# == 2 )) || { echo "Usage: verify.sh <model> <variant>"; exit 2; }
MODEL="$1"; VARIANT="$2"
require_env_file
load_recipe "$MODEL" "$VARIANT"

# Sampler declaration gate (sampler-audit 2026-08-17, see CLAUDE.md "Sampler
# recipes"): a recipe cannot pass verify.sh without an explicit sampler.conf
# consistent with what its serve script(s) actually pass. Checked before
# launch.sh so a bad declaration fails fast without touching the GPU.
if ! python3 "$REPO_ROOT/scripts/sampler_lib.py" check "$RECIPE_DIR"; then
  c_red "VERIFY FAIL: sampler.conf missing or inconsistent for $MODEL/$VARIANT"
  exit 1
fi

"$REPO_ROOT/scripts/launch.sh" "$MODEL" "$VARIANT" up

if [[ "$TYPE" == "compose" ]] && compose -f "$COMPOSE_FILE" logs 2>&1 | grep -q "no usable GPU found"; then
  c_red "VERIFY FAIL: engine fell back to CPU (no usable GPU found in container)"
  "$REPO_ROOT/scripts/launch.sh" "$MODEL" "$VARIANT" down
  exit 1
fi

echo "POSTing test prompt to :${PORT}${BASE_PATH}/chat/completions (model=$MODEL_NAME) ..."
RESP=$(curl -fsS -m 300 "http://127.0.0.1:${PORT}${BASE_PATH}/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"${MODEL_NAME}\",
       \"messages\": [{\"role\": \"user\", \"content\": \"Reply with exactly the two words: STRIX OK\"}],
       \"max_tokens\": 512, \"temperature\": 0}") || {
  [[ "$TYPE" == "compose" ]] && compose -f "$COMPOSE_FILE" logs --tail 50
  die "chat completion request failed"
}

CONTENT=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])' <<<"$RESP") || {
  c_red "unexpected response shape:"; echo "$RESP"
  CONTENT=""
}
echo "Model said: $CONTENT"

if grep -qi "STRIX" <<<"$CONTENT"; then
  c_green "VERIFY PASS: $MODEL/$VARIANT"
  RESULT=0
else
  c_red "VERIFY FAIL: response did not contain STRIX"
  RESULT=1
fi

[[ "$TYPE" != "external" ]] && "$REPO_ROOT/scripts/launch.sh" "$MODEL" "$VARIANT" down
exit "$RESULT"
