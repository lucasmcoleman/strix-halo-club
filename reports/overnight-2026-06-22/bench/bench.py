#!/usr/bin/env python3
"""
bench.py - Precise LLM benchmark for cold-load/TTFT/decode speed
Usage: python3 bench.py <model_path> <model_name> <port>
"""
import sys, time, json, subprocess, requests, os, signal

MODEL_PATH = sys.argv[1]
MODEL_NAME = sys.argv[2]  
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 9091

LLAMA_SERVER = "/server/ai/strix-halo-club/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server"
BASE_URL = f"http://127.0.0.1:{PORT}"

# Test prompts
TTFT_PROMPT = (
    "Analyze this Python function and identify any bugs:\n\n"
    "```python\ndef fib(n):\n    if n <= 0: return []\n    elif n == 1: return [0]\n"
    "    result = [0, 1]\n    for i in range(2, n):\n        result.append(result[-1] + result[-2])\n"
    "    return result\n```\n\nProvide a brief analysis."
)

DECODE_PROMPT = (
    "Write a detailed technical explanation of how transformer attention mechanisms work "
    "in machine learning, covering self-attention, multi-head attention, and positional encoding. "
    "Be thorough and include the mathematical formulation."
)

QUALITY_PROMPTS = [
    # Tool-call style
    {
        "name": "tool_call",
        "prompt": (
            'You have access to a function called `get_weather(city: str) -> dict`. '
            'A user says: "What\'s the weather like in Tokyo?" '
            'Respond with ONLY a JSON object like: {"function": "get_weather", "arguments": {"city": "Tokyo"}}. '
            'No other text.'
        )
    },
    # Short reasoning
    {
        "name": "reasoning",
        "prompt": (
            "A train travels from A to B at 60 km/h and returns at 40 km/h. "
            "What is the average speed for the round trip? Show your reasoning."
        )
    },
    # JSON extraction
    {
        "name": "json_extract",
        "prompt": (
            'Extract the following fields from this text and return ONLY valid JSON: '
            '"John Smith, age 34, works as a software engineer at Acme Corp in San Francisco. '
            'Contact: john.smith@acme.com, phone +1-415-555-0123."\n'
            'Fields: name, age, job_title, company, city, email, phone'
        )
    },
    # Instruction following
    {
        "name": "instruction",
        "prompt": "List exactly 5 programming languages that support both functional and object-oriented programming paradigms. Format as a numbered list."
    },
]

def wait_for_health(port, timeout=120):
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
            if r.status_code == 200:
                return time.time() - start
        except:
            pass
        time.sleep(0.3)
    return None

def measure_ttft_streaming(prompt, port, max_tokens=80):
    """Measure TTFT via streaming - time from request send to first token received."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True
    }
    start = time.time()
    first_token_time = None
    full_text = ""
    token_count = 0
    
    try:
        with requests.post(url, json=payload, stream=True, timeout=60) as r:
            for line in r.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith('data: '):
                        data = line[6:]
                        if data == '[DONE]':
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk.get('choices', [{}])[0].get('delta', {})
                            # Accept BOTH content and reasoning_content (thinking models)
                            content = delta.get('content') or delta.get('reasoning_content', '')
                            if content and first_token_time is None:
                                first_token_time = time.time()
                            if content:
                                full_text += content
                                token_count += 1
                        except:
                            pass
    except Exception as e:
        return None, None, None, str(e)
    
    end = time.time()
    ttft = (first_token_time - start) * 1000 if first_token_time else None
    total_ms = (end - start) * 1000
    return ttft, total_ms, full_text, None

def measure_decode_speed(prompt, port, max_tokens=300):
    """Measure decode speed using llama.cpp's timing info."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False
    }
    start = time.time()
    try:
        r = requests.post(url, json=payload, timeout=180)
        elapsed = time.time() - start
        data = r.json()
        
        completion_tokens = data.get('usage', {}).get('completion_tokens', 0)
        # llama.cpp extension: timings in response
        timings = data.get('timings', {})
        if timings:
            predicted_n = timings.get('predicted_n', completion_tokens)
            predicted_ms = timings.get('predicted_ms', elapsed * 1000)
            toks_per_s = predicted_n / (predicted_ms / 1000) if predicted_ms > 0 else 0
            prompt_n = timings.get('prompt_n', 0)
            prompt_ms = timings.get('prompt_ms', 0)
            prompt_toks_per_s = prompt_n / (prompt_ms / 1000) if prompt_ms > 0 else 0
            return {
                'toks_per_s': toks_per_s,
                'prompt_toks_per_s': prompt_toks_per_s,
                'completion_tokens': predicted_n,
                'prompt_tokens': prompt_n,
                'elapsed_ms': elapsed * 1000
            }
        else:
            # Fallback: wall clock
            toks_per_s = completion_tokens / elapsed if elapsed > 0 else 0
            return {
                'toks_per_s': toks_per_s,
                'prompt_toks_per_s': 0,
                'completion_tokens': completion_tokens,
                'prompt_tokens': data.get('usage', {}).get('prompt_tokens', 0),
                'elapsed_ms': elapsed * 1000
            }
    except Exception as e:
        return {'error': str(e)}

def quality_check(port):
    results = {}
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    for q in QUALITY_PROMPTS:
        payload = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": q['prompt']}],
            "max_tokens": 800,  # Enough for thinking + answer
            "stream": False
        }
        try:
            r = requests.post(url, json=payload, timeout=180)
            data = r.json()
            msg = data.get('choices', [{}])[0].get('message', {})
            # Get final answer (content), not thinking (reasoning_content)
            answer = msg.get('content', '').strip()
            if not answer:
                # Fallback: check reasoning_content
                answer = msg.get('reasoning_content', '').strip()
                if answer:
                    answer = f"[thinking only]: {answer[:200]}"
            results[q['name']] = answer
        except Exception as e:
            results[q['name']] = f"ERROR: {e}"
    return results

def get_memory_usage(pid):
    """Get RSS and GPU memory."""
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    rss_kb = int(line.split()[1])
                    return rss_kb / 1024  # MB
    except:
        pass
    return None

def get_gpu_memory():
    """Get GTT used (system RAM used as GPU memory for AMD iGPU/APU)."""
    try:
        result = subprocess.run(['rocm-smi', '--showmeminfo', 'gtt'], 
                              capture_output=True, text=True, timeout=5)
        for line in result.stdout.split('\n'):
            if 'Used Memory' in line:
                val = int(line.split()[-1])
                return val / 1024 / 1024 / 1024  # GB
    except:
        pass
    return None

print(f"\n{'='*60}")
print(f"BENCHMARKING: {MODEL_NAME}")
print(f"Model: {MODEL_PATH}")
print(f"Port: {PORT}")
print(f"{'='*60}\n")

# --- PHASE 1: Cold load ---
print("Phase 1: Cold load")
print("-" * 40)

# Try to drop caches
os.system("sync")
try:
    with open('/proc/sys/vm/drop_caches', 'w') as f:
        f.write('3\n')
    print("Page cache dropped")
except:
    print("Note: Could not drop page cache (non-root), will measure anyway")

env = os.environ.copy()
env['HSA_OVERRIDE_GFX_VERSION'] = '11.5.1'

load_start = time.time()
proc = subprocess.Popen(
    [LLAMA_SERVER,
     '--model', MODEL_PATH,
     '--host', '127.0.0.1',
     '--port', str(PORT),
     '-ngl', '999',
     '--flash-attn', 'on',
     '--jinja',
     '-c', '8192',
     '--parallel', '1'],
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True
)

health_wait = wait_for_health(PORT, timeout=120)

if health_wait is None:
    print("ERROR: Server failed to start within 120s")
    proc.kill()
    sys.exit(1)

load_ms = (time.time() - load_start) * 1000
print(f"Load time (to /health 200): {load_ms:.0f}ms ({load_ms/1000:.1f}s)")

# Brief pause to let GPU settle
time.sleep(1)

# --- PHASE 2: TTFT (warm) ---
print("\nPhase 2: TTFT (warm, ~150 tok context)")
print("-" * 40)

# Warm-up: one tiny request first (avoid JIT-compile overhead in first real measure)
try:
    requests.post(f"{BASE_URL}/v1/chat/completions",
                  json={"model": MODEL_NAME, "messages": [{"role": "user", "content": "Hi"}],
                        "max_tokens": 5, "stream": False}, timeout=30)
    print("Warm-up done")
except:
    print("Warm-up failed (continuing)")

time.sleep(0.5)

ttft_ms, total_ms, first_response, err = measure_ttft_streaming(TTFT_PROMPT, PORT, max_tokens=80)
if err:
    print(f"TTFT error: {err}")
    # Fallback: non-streaming TTFT
    try:
        t0 = time.time()
        r = requests.post(f"{BASE_URL}/v1/chat/completions",
                         json={"model": MODEL_NAME, "messages": [{"role": "user", "content": TTFT_PROMPT}],
                               "max_tokens": 5, "stream": False}, timeout=60)
        ttft_ms = (time.time() - t0) * 1000
        first_response = r.json().get('choices', [{}])[0].get('message', {}).get('content', '')
        print(f"TTFT (non-streaming fallback, 5 tok): {ttft_ms:.0f}ms")
        total_ms = ttft_ms
    except Exception as e2:
        print(f"Fallback also failed: {e2}")
        ttft_ms = None
        first_response = ""
elif ttft_ms is None:
    print("TTFT: stream connected but no content tokens received")
    ttft_ms = total_ms  # use total as proxy
    print(f"Using total time: {ttft_ms:.0f}ms")
else:
    print(f"TTFT: {ttft_ms:.0f}ms")
    print(f"Total (80 tok): {total_ms:.0f}ms")
    print(f"First response preview: {first_response[:100]}...")

# --- PHASE 3: Decode speed ---
print("\nPhase 3: Decode speed (~1k context, 300 tok output)")
print("-" * 40)

decode_result = measure_decode_speed(DECODE_PROMPT, PORT, max_tokens=300)
if 'error' in decode_result:
    print(f"Decode error: {decode_result['error']}")
else:
    print(f"Decode speed: {decode_result['toks_per_s']:.1f} tok/s")
    print(f"Prompt ingestion: {decode_result['prompt_toks_per_s']:.1f} tok/s")
    print(f"Tokens generated: {decode_result['completion_tokens']}")
    print(f"Prompt tokens: {decode_result['prompt_tokens']}")

# --- PHASE 4: Memory footprint ---
print("\nPhase 4: Memory footprint")
print("-" * 40)
rss_mb = get_memory_usage(proc.pid)
gtt_gb = get_gpu_memory()
print(f"Server RSS: {rss_mb:.0f}MB" if rss_mb else "RSS: N/A")
print(f"GPU GTT used: {gtt_gb:.1f}GB" if gtt_gb else "GTT: N/A")

# --- PHASE 5: Quality spot check ---
print("\nPhase 5: Quality spot check")
print("-" * 40)
quality_results = quality_check(PORT)
for name, answer in quality_results.items():
    print(f"\n[{name}]")
    print(answer[:300] if len(answer) > 300 else answer)

# --- SUMMARY ---
print(f"\n{'='*60}")
print(f"SUMMARY: {MODEL_NAME}")
print(f"{'='*60}")
print(f"Cold load:  {load_ms:.0f}ms ({load_ms/1000:.1f}s)")
print(f"TTFT:       {ttft_ms:.0f}ms" if ttft_ms else "TTFT: N/A")
print(f"Decode:     {decode_result.get('toks_per_s', 'N/A'):.1f} tok/s" if 'toks_per_s' in decode_result else "Decode: N/A")
print(f"RSS:        {rss_mb:.0f}MB" if rss_mb else "RSS: N/A")
print(f"GTT:        {gtt_gb:.1f}GB" if gtt_gb else "GTT: N/A")
print(f"{'='*60}")

# Save results
results = {
    'model': MODEL_NAME,
    'model_path': MODEL_PATH,
    'load_ms': load_ms,
    'ttft_ms': ttft_ms,
    'decode_toks_per_s': decode_result.get('toks_per_s'),
    'prompt_toks_per_s': decode_result.get('prompt_toks_per_s'),
    'rss_mb': rss_mb,
    'gtt_gb': gtt_gb,
    'quality': quality_results
}
outfile = f"/server/ai/strix-halo-club/overnight/bench/{MODEL_NAME.replace('/', '_')}_results.json"
with open(outfile, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved: {outfile}")

# Teardown
print("\nTearing down server...")
proc.terminate()
try:
    proc.wait(timeout=10)
except:
    proc.kill()
print("Done.")
