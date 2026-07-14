# Hermes NPU offload benchmark (FastFlowLM) — 2026-06-18

**Supersedes** the earlier `hermes-npu-findings-2026-06-18.md` (whose "no tool-calling / broken pull" conclusions
were **Lemonade-wrapper bugs**, not NPU limits). This report uses the **native `flm` CLI** (pull + serve, tool-calling
enabled) — the correct Linux NPU path on the Strix Halo (XDNA NPU). 9 models, identical suite to the GPU report
(21 intelligence + 20 tool-calling + 3 multi-turn), graded by dual agents + adjudication.

## Why the NPU matters here
~3.5× slower than the GPU, but **uses zero GPU memory and runs cool** — a genuine low-heat offload lane so the
GPU stays free for the main tool-calling driver (and so the box behaves on hot days). The question this answers:
*which NPU model is the best offload, including for tool use?*

## Ranking

| # | Model (flm) | Comp | Intel | Tool | Multiturn | tool-calls/20 | dec @1k/@4k | TTFT |
|--|--|--|--|--|--|--|--|--|
| 1 | **qwen3-it:4b** | **74.2** | 76 | **73** | 17 | **13** | **18.9 / 16.9** | 1.5s |
| 2 | gpt-oss:20b | 61.9 | **83** | 23 | 0 | 0 | 17.6 / 16.9 | 5.4s |
| 3 | phi4-mini-it:4b | 56.6 | 57 | 30 | 17 | 0 | 17.6 / 16.0 | 1.4s |
| 4 | qwen3:8b | 56.5 | 79 | 58 | 0 | 7 | 10.7 / 10.0 | 2.1s |
| 5 | qwen3.5:4b | 56.0 | 64 | **73** | 0 | **13** | 11.5 / 11.1 | 2.4s |
| 6 | qwen3.5:9b | 55.5 | 74 | 70 | 17 | **13** | 7.9 / 7.8 | 2.7s |
| 7 | llama3.1:8b | 52.6 | 74 | 33 | 17 | 0 | 11.1 / 10.4 | 2.5s |
| 8 | gemma3:4b | 51.1 | 62 | 23 | 0 | 0 | 15.5 / 15.1 | 1.5s |
| 9 | deepseek-r1:8b | 37.2 | 52 | 15 | 0 | 0 | 9.9 / 9.3 | 2.5s |

Composite = agentic (tool 60% + multiturn 40%) 35% · intelligence 35% · speed 30%. Decode in tok/s.
(Memory column omitted — the NPU footprints are small but the per-run figures were cache-polluted and unreliable;
NPU weights are ~3–14GB and, crucially, sit in **system RAM, not GPU GTT**.)

## The decisive finding: tool-calling on the NPU is **Qwen-only**
FastFlowLM *supports* OpenAI tool-calling, but **only the Qwen3/3.5 family actually emits tool calls** on this build:
- **qwen3-it:4b, qwen3.5:4b (73), qwen3.5:9b (70), qwen3:8b (58)** — real structured calls.
- **gpt-oss, llama3.1, phi4-mini, gemma3, deepseek-r1 → 0 tool calls** — they answer in prose; FLM doesn't parse
  their tool templates. (gpt-oss-20b is *smart* on NPU — intel 83, the best — but cannot tool-call here.)

So if you want a **tool-calling NPU offload, it must be a Qwen model.** For *non-tool* smart offload (summarize,
extract, classify, reason), gpt-oss:20b and qwen3:8b lead on intelligence.

## Recommendation
- **Primary NPU offload: `qwen3-it:4b`.** Only model that's both tool-capable (73) and decently smart (76), and
  it's the fastest (19 tok/s) with the lowest TTFT (1.5s). Ideal for handing Hermes' *lighter tool-using
  sub-tasks* to the NPU while the GPU runs `qwen3.6-35b-a3b` for the heavy lifting.
- **Bigger/smarter Qwen option:** `qwen3.5:9b` (intel 74, tool 70) if you want more capability and can accept
  ~8 tok/s. `qwen3:8b` is a middle point (intel 79, tool 58, 11 tok/s).
- **Non-tool brain on NPU:** `gpt-oss:20b` (intel 83) for pure text/reasoning offload where no tools are needed.
- **Avoid for agent work:** llama3.1/gemma3/phi4-mini/deepseek-r1 — no tool-calling on FLM and middling intel.

## Speed & context notes
- NPU decode is **context-stable** (1k vs 4k barely changes) — unlike the GPU where dense models collapse. Good
  for steady offload.
- 4B models run ~17–19 tok/s; 8–9B drop to ~8–11. The 9B (qwen3.5) is the slowest at ~8 tok/s.
- Served with `flm serve <tag> --port 8555 -c 8192`; context is per-load (`-c`), NPU KV is modest.

## How to deploy as an offload lane
1. `flm pull qwen3-it:4b` then `flm serve qwen3-it:4b --port 8555 -c 8192` (OpenAI endpoint at
   `http://127.0.0.1:8555/v1`, API key `flm`).
2. Add it to LiteLLM as a model pointing at that endpoint; route Hermes' light/parallel tool tasks there.
3. It runs on the NPU — GPU stays fully free for the main driver, and heat stays low.

## Context: this is the only Linux NPU path
AMD's OGA/Ryzen-AI NPU path (the 16K-context model collection, custom model builds via Quark→`model-generate`)
is **Windows-only** today (the `model-generate` step + NPU runtime require Windows + Ryzen AI; `lemonade` reports
`ryzenai-llm npu: Requires Windows`). On this Linux server, **FastFlowLM is it** — and it's sufficient for a
Qwen-based tool-calling offload. Revisit OGA if AMD ships a Linux NPU runtime (the active 1.7.x releases suggest
it's coming) or if a dedicated Ryzen-AI **Windows** machine is added.

*Data: `bench-2026-06-18/raw/npuf_*.json`, grades `grades-npu.raw`, metrics `npu-metrics.json`. Native-flm sweep:
`npu-flm-orchestrate.py`. Main GPU report: `hermes-daily-driver-2026-06-18.md`.*
