# Faster Daily Driver: Benchmark Report

**Date:** 2026-06-22  
**Box:** Strix Halo gfx1151 (122 GB RAM, GTT-offloaded GPU memory)  
**Engine:** `/server/ai/strix-halo-club/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server` v9311 (ROCmFP4 build), `HSA_OVERRIDE_GFX_VERSION=11.5.1`, `-ngl 999 --flash-attn on --jinja`  
**Methodology:** No vLLM. All models served identically via the ROCmFP4 llama.cpp build. Root cache-drop was unavailable (non-root), so cold-load times are OS-file-cache-dependent; first-run numbers (after fresh download or after page cache eviction) reflect real cold load. TTFT measured via streaming to first reasoning/content token. Decode via llama.cpp `timings` in response.

---

## Results Table

| Model | Load (cold) | TTFT (warm) | Decode | GTT footprint | Quality |
|---|---|---|---|---|---|
| **Nex-N2-mini ROCmFP4** (baseline) | **6–9 s** | **375–460 ms** | **19.5 tok/s** | **21–26 GB** | Excellent |
| **Qwen3.5-9B Q4_K_M** | **~2.0 s** | **~250 ms** | **15.5 tok/s** | **~11 GB** | Excellent |
| **Qwen3.5-4B Q4_K_M** | **~1.7 s** | **~186 ms** | **~18.8 tok/s** | **~9 GB** | Good |

---

## Measurement Details

### Cold Load (server start → `/health` 200)

- **Nex-N2-mini:** 8.6 s (first measure, freshest cold), 3.9 s (second, partially warm page cache). Real-world on-demand cold load: **6–9 s** (consistent with the `serve.sh` comment "6 s load"). At 19 GB on disk, this is a 19 GB file read from spinning/NVMe into GTT.
- **Qwen3.5-9B:** 1.96 s (first run, immediately after fresh download — genuine cold). Second run: 2.0 s. Cold load is consistently **~2 s**.
- **Qwen3.5-4B:** 1.65 s first run. Consistently **~1.7 s**.

Speed-up vs Nex-N2: 9B is **3–4× faster** to load, 4B is **4–5× faster**.

### TTFT (time to first token, warm server)

Measured via streaming, counting the first `reasoning_content` OR `content` token (both Qwen3.5 and Nex-N2 are thinking models; the initial token is a reasoning token, which is the latency users feel in non-streaming clients).

- **Nex-N2-mini:** 375–460 ms (variance across two runs), warm server.
- **Qwen3.5-9B:** ~250 ms.
- **Qwen3.5-4B:** ~186 ms.

Speed-up vs Nex-N2: 9B is **~1.6×** faster TTFT; 4B is **~2×** faster TTFT.

### Decode Speed (tok/s)

Measured via llama.cpp `timings.predicted_ms` on 300–400 generated tokens.

- **Nex-N2-mini:** 19.5 tok/s at ~45-token context, 19.5 tok/s confirmed across runs.
- **Qwen3.5-9B:** 15.5 tok/s at 45-token context, 15.4 tok/s at 414-token context. Consistent.
- **Qwen3.5-4B:** 18.8 tok/s at 45-token context, 18.7 tok/s at 346-token context. Consistent.

**Decode speed is bottleneck for long outputs.** 4B is nearly identical to Nex-N2 (18.8 vs 19.5); 9B is ~20% slower.

### Memory Footprint (GTT = system RAM used by AMD iGPU/APU)

- **Nex-N2-mini:** 21–26 GB GTT (19 GB GGUF → some overhead). Model file: 19 GB.
- **Qwen3.5-9B:** ~11–13 GB GTT. Model file: 5.75 GB.
- **Qwen3.5-4B:** ~9 GB GTT. Model file: 2.81 GB.

All three fit easily within the 71 GB available. Nex-N2 uses **2× more GTT** than 9B, **3× more** than 4B — relevant for coexistence with other models.

---

## Quality Spot-Check

Four prompts tested: tool-call JSON output, math reasoning, JSON extraction from text, instruction following. Tested with thinking mode (default) and non-thinking (`enable_thinking: false`).

### Tool call (JSON output)

| Model | Output |
|---|---|
| Nex-N2 | `{"function":"get_weather","arguments":{"city":"Tokyo"}}` ✓ |
| Qwen3.5-9B | `{"function": "get_weather", "arguments": {"city": "Tokyo"}}` ✓ |
| Qwen3.5-4B | `{"function": "get_weather", "arguments": {"city": "Tokyo"}}` ✓ |

All three: correct, exact JSON, no extra text.

### Math reasoning (harmonic mean average speed)

Correct answer: 48 km/h.

| Model | Quality |
|---|---|
| Nex-N2 | Correct derivation (LaTeX), arrives at 48 km/h. ✓ |
| Qwen3.5-9B | Correct derivation with explanation of why arithmetic mean is wrong. ✓ |
| Qwen3.5-4B | Correct answer, explains harmonic mean approach. ✓ |

### JSON extraction (structured data from text)

| Model | Output |
|---|---|
| Nex-N2 | Correct JSON, all 7 fields, proper types (age: int). ✓ |
| Qwen3.5-9B | Correct JSON, all 7 fields, proper types. ✓ |
| Qwen3.5-4B | Correct JSON, all 7 fields, proper types. ✓ |

### Instruction following (list 5 languages)

All three gave correct numbered lists (Scala, Python, C#, Kotlin/Ruby/JavaScript variants). ✓

### Code review (~400-token Python code context)

| Model | Quality |
|---|---|
| Nex-N2 | Good but slightly terse thinking style, correct issues identified. |
| Qwen3.5-9B | Detailed, correctly identifies `shutdown()` sentinel bug and other design issues. ✓✓ |
| Qwen3.5-4B | Identifies sentinel bug, structured review with sections. ✓ |

### Thinking mode notes

Both Qwen3.5 models (9B and 4B) default to extended thinking with verbose internal traces. For short tasks, the thinking overhead pads completion time. Use `chat_template_kwargs: {enable_thinking: false}` for latency-sensitive tasks (tool calls, quick extractions). Nex-N2-mini is leaner in thinking by default (shorter traces).

**Quality verdict:** All three models pass all four quality checks with correct answers. 9B is the most verbose and thorough; 4B is competent but occasionally needs more tokens for full thinking completion. Neither Qwen model is a meaningful quality downgrade from Nex-N2-mini for daily-driver agentic/tool-call/reasoning tasks.

---

## Recommendation

### TL;DR

**Switch to Qwen3.5-4B Q4_K_M as the default fast daily driver. Keep Nex-N2-mini available for complex multi-turn agentic tasks.**

### Why 4B wins for daily driver

The user's pain is **cold-load time**. On-demand loading means every idle-then-active cycle is a cold-load event.

| Metric | Nex-N2-mini | Qwen3.5-4B | Delta |
|---|---|---|---|
| Cold load | 6–9 s | ~1.7 s | **4–5× faster** |
| TTFT | ~400 ms | ~186 ms | **2× faster** |
| Decode | 19.5 tok/s | 18.8 tok/s | essentially equal |
| GTT | 21–26 GB | ~9 GB | **3× smaller** |
| Quality (tool/JSON/reasoning) | Excellent | Good | minimal gap |

The cold-load gap (6–9 s vs 1.7 s) is the dominant practical difference. At 18.8 tok/s decode, 4B is barely slower than Nex-N2's 19.5 — so output speed is not a regression. The quality gap on simple daily tasks is negligible.

### Why not 9B?

9B loads in 2 s (also fast), but decodes at 15.5 tok/s — **20% slower** than Nex-N2's 19.5 tok/s. For a 200-token response, that's 13 s vs 10 s — noticeable. 4B decodes at 18.8 (essentially tied with Nex-N2) while loading 4× faster and using 3× less GTT. 9B is a worse tradeoff than 4B on this hardware.

### When to prefer Nex-N2-mini

- Complex multi-turn agentic loops with deep context reasoning
- Vision tasks (Nex-N2-mini has vision capability; Qwen3.5-4B Q4_K_M does not)
- Tasks where intel 83 / tool 82 benchmark score matters (Nex-N2 was tuned for agentic benchmarks)
- When the session will be long anyway (cold-load amortized, Nex-N2's quality wins)

The 5-minute TTL in llama-swap means Nex-N2 loads fresh every 5 min of idle. If you use it for quick one-off questions, you're paying 6–9 s every time. 4B eliminates that tax.

---

## Wiring the Winner into llama-swap

Add to your llama-swap config (or `stack/llama-swap.yaml` in this repo):

```yaml
  "bartowski/Qwen_Qwen3.5-4B-GGUF":
    proxy: "http://127.0.0.1:4821"
    cmd: "/server/ai/strix-halo-club/models/qwen3.5-4b/serve.sh"
    cmdStop: "pkill -f 'llama-server.*4821' || true"
    checkEndpoint: "/health"
    ttl: 180  # 3 min idle — 2.8GB model, <2s reload, no reason to keep warm
    aliases:
      - "qwen3.5-4b"
      - "qwen-fast"
      - "fast"
```

Create `/server/ai/strix-halo-club/models/qwen3.5-4b/serve.sh`:

```bash
#!/usr/bin/env bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
exec /server/ai/strix-halo-club/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server \
    --model /server/ai/models/bartowski/Qwen_Qwen3.5-4B-GGUF/Qwen_Qwen3.5-4B-Q4_K_M.gguf \
    --host 127.0.0.1 \
    --port 4821 \
    --alias qwen3.5-4b \
    -ngl 999 \
    --flash-attn on \
    --jinja \
    -c 8192 \
    --parallel 1
```

**For LiteLLM:** point it at `http://localhost:4004/v1` (llama-swap's port) with model name `bartowski/Qwen_Qwen3.5-4B-GGUF` or alias `qwen-fast`.

**Thinking mode in clients:** Pass `"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}` for latency-sensitive one-shot tasks (tool calls, extractions). Leave default (thinking on) for reasoning-heavy tasks.

---

## Model Paths (for reference)

- Nex-N2-mini: `/server/ai/models/plunderstruck/Nex-N2-mini-ROCmFP4-GGUF/Nex-N2-mini-ROCmFP4-STRIX-embF16-imatrix-headQ6.gguf` (19 GB)
- Qwen3.5-9B Q4_K_M: `/server/ai/models/bartowski/Qwen_Qwen3.5-9B-GGUF/Qwen_Qwen3.5-9B-Q4_K_M.gguf` (5.75 GB) — downloaded tonight
- Qwen3.5-4B Q4_K_M: `/server/ai/models/bartowski/Qwen_Qwen3.5-4B-GGUF/Qwen_Qwen3.5-4B-Q4_K_M.gguf` (2.81 GB) — downloaded tonight

---

*Generated by overnight autonomous benchmark run, 2026-06-22*
