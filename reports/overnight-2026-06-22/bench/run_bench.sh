#!/usr/bin/env bash
# run_bench.sh - Benchmark a single model
# Usage: run_bench.sh <model_path> <model_name> <port> [extra_flags]
# Requires: HSA_OVERRIDE_GFX_VERSION already exported or set in wrapper

set -e

MODEL_PATH="$1"
MODEL_NAME="$2"
PORT="${3:-9091}"
EXTRA_FLAGS="${4:-}"

LLAMA_SERVER=/server/ai/strix-halo-club/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server
BENCH_DIR=/server/ai/strix-halo-club/overnight/bench

export HSA_OVERRIDE_GFX_VERSION=11.5.1
export LD_LIBRARY_PATH=/server/ai/strix-halo-club/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin:${LD_LIBRARY_PATH:-}

echo "=== BENCHMARKING: $MODEL_NAME ==="
echo "Model: $MODEL_PATH"
echo "Port: $PORT"

# 1. COLD LOAD TIME
echo ""
echo "--- Phase 1: Cold load time ---"
# Drop file caches to simulate true cold load
sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true

LOAD_START=$(date +%s%3N)

# Start server in background
$LLAMA_SERVER \
    --model "$MODEL_PATH" \
    --host 127.0.0.1 \
    --port "$PORT" \
    -ngl 999 \
    --flash-attn on \
    --jinja \
    -c 8192 \
    --parallel 1 \
    $EXTRA_FLAGS \
    > "$BENCH_DIR/${MODEL_NAME}-server.log" 2>&1 &
SERVER_PID=$!
echo "Server PID: $SERVER_PID"

# Wait for health
HEALTH_TIMEOUT=120
HEALTH_ELAPSED=0
while [ $HEALTH_ELAPSED -lt $HEALTH_TIMEOUT ]; do
    if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
        LOAD_END=$(date +%s%3N)
        LOAD_MS=$((LOAD_END - LOAD_START))
        echo "HEALTH OK after ${LOAD_MS}ms"
        break
    fi
    sleep 0.5
    HEALTH_ELAPSED=$((HEALTH_ELAPSED + 1))
done

if [ $HEALTH_ELAPSED -ge $HEALTH_TIMEOUT ]; then
    echo "ERROR: Server failed to start within ${HEALTH_TIMEOUT}s"
    kill $SERVER_PID 2>/dev/null || true
    exit 1
fi

# 2. TTFT - warm (server is up, do a short request ~200 token context)
echo ""
echo "--- Phase 2: TTFT (warm, ~200 tok context) ---"
TTFT_PROMPT="You are an expert programmer. Analyze the following Python code and identify any bugs or performance issues:\n\n\`\`\`python\ndef fibonacci(n):\n    if n <= 0:\n        return []\n    elif n == 1:\n        return [0]\n    elif n == 2:\n        return [0, 1]\n    result = [0, 1]\n    for i in range(2, n):\n        result.append(result[-1] + result[-2])\n    return result\n\nprint(fibonacci(10))\n\`\`\`\n\nProvide a brief analysis."

TTFT_START=$(date +%s%3N)
TTFT_RESPONSE=$(curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"$MODEL_NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"$TTFT_PROMPT\"}], \"max_tokens\": 50, \"stream\": false}" \
    --max-time 60 2>/dev/null)
TTFT_END=$(date +%s%3N)

if [ -n "$TTFT_RESPONSE" ]; then
    TTFT_MS=$((TTFT_END - TTFT_START))
    # Extract timing from response
    echo "TTFT response time (first+50 tokens): ${TTFT_MS}ms"
    PROMPT_EVAL_MS=$(echo "$TTFT_RESPONSE" | python3 -c "import json,sys; d=json.load(sys.stdin); u=d.get('usage',{}); print(u.get('prompt_eval_duration_ms', u.get('timings',{}).get('prompt_n',0)))" 2>/dev/null || echo "N/A")
    echo "Prompt tokens: $(echo "$TTFT_RESPONSE" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('usage',{}).get('prompt_tokens','?'))" 2>/dev/null)"
    echo "Completion tokens: $(echo "$TTFT_RESPONSE" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('usage',{}).get('completion_tokens','?'))" 2>/dev/null)"
else
    echo "TTFT ERROR: no response"
    TTFT_MS="FAILED"
fi

# 3. DECODE SPEED - ~1k context, longer output
echo ""
echo "--- Phase 3: Decode speed (1k context, ~200 tok output) ---"
DECODE_PROMPT="You are a helpful assistant. Write a detailed technical explanation of how transformers work in machine learning, covering attention mechanisms, positional encoding, and the encoder-decoder architecture. Be thorough and technical."

DECODE_RESPONSE=$(curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"$MODEL_NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"$DECODE_PROMPT\"}], \"max_tokens\": 300, \"stream\": false}" \
    --max-time 120 2>/dev/null)

if [ -n "$DECODE_RESPONSE" ]; then
    DECODE_TOKS=$(echo "$DECODE_RESPONSE" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('usage',{}).get('completion_tokens','?'))" 2>/dev/null)
    # llama.cpp puts timings in the response under 'timings' key
    DECODE_TOKS_S=$(echo "$DECODE_RESPONSE" | python3 -c "
import json,sys
d=json.load(sys.stdin)
t=d.get('timings',{})
if t:
    n=t.get('predicted_n',0)
    ms=t.get('predicted_ms',0)
    if n and ms:
        print(f'{n/(ms/1000):.1f}')
    else:
        print('N/A')
else:
    print('N/A')
" 2>/dev/null)
    echo "Completion tokens: $DECODE_TOKS"
    echo "Decode speed: ${DECODE_TOKS_S} tok/s"
else
    echo "DECODE ERROR: no response"
fi

# 4. FOOTPRINT - check RSS and GPU memory
echo ""
echo "--- Phase 4: Memory footprint ---"
RSS_MB=$(ps aux | awk -v pid=$SERVER_PID '$2==pid{print int($6/1024)"MB"}')
echo "RSS (RAM): $RSS_MB"
VRAM_USED=$(rocm-smi --showmeminfo vram 2>/dev/null | grep "Used Memory" | awk '{print $6/1024/1024/1024"GB"}')
echo "VRAM used: $VRAM_USED"
# GTT (system RAM used as GPU memory)
GTT_USED=$(rocm-smi --showmeminfo gtt 2>/dev/null | grep "Used Memory" | awk '{print $6/1024/1024/1024"GB"}' || echo "N/A")
echo "GTT used: $GTT_USED"

echo ""
echo "=== SUMMARY FOR $MODEL_NAME ==="
echo "Load time: ${LOAD_MS}ms"
echo "TTFT (50 tok): ${TTFT_MS}ms"
echo "Decode: ${DECODE_TOKS_S} tok/s"
echo "RSS: $RSS_MB"

# Save summary
echo "$MODEL_NAME|${LOAD_MS}|${TTFT_MS}|${DECODE_TOKS_S}|${RSS_MB}" >> "$BENCH_DIR/results.csv"

# Teardown
echo ""
echo "--- Teardown: killing server ---"
kill $SERVER_PID 2>/dev/null || true
sleep 5
# Verify process gone
ps aux | awk -v pid=$SERVER_PID '$2==pid' | grep -q . && kill -9 $SERVER_PID 2>/dev/null || true
echo "Server torn down"
