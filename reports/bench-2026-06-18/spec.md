# Hermes daily-driver benchmark — spec

**Goal:** Identify the best local model(s) + serving config to be the daily driver for the
"Hermes" autonomous tool-calling agent on the Ryzen AI MAX+ 395 (128GB unified, gfx1151 + XDNA NPU),
served via OpenAI-compatible endpoints behind LiteLLM/OpenWebUI.

## Backends under test
- **LM Studio** (`:1234`, GPU/ROCm) — `lms load/unload`, supports `-c <ctx>`.
- **Lemonade** (`:13305`, NPU via FastFlowLM `flm`, + llamacpp rocm/vulkan) — `lemonade load/unload`.
- **llama-swap** (`:4004`, llama.cpp ROCm + vLLM + ds4 native) — `/unload` endpoint; recipe-fixed ctx.

GPU/NPU are a **shared serial resource** → exactly one model loaded at a time, globally. Capture is
sequential; idle is forced between every model (unload all 3 backends, wait for RAM to recover).

## Candidates (agent-capable only; excluded: <~7B, OCR, embed, vision-only, raw diffusion image)
Tier-1 (prime daily-driver): gpt-oss-20b (LMS + Lemonade-NPU), qwen3.6-27b-mtp (LMS + llama-swap),
qwen3.6-35b-a3b-mtp, glm-4.7-flash, nemotron-cascade-2-30b-a3b, Step-3.7-Flash, MiniMax-M2.7-REAP,
deepseek-v4-flash, Qwen3.5-27B-AWQ (vLLM).
Tier-2 (intelligence ceiling / reference): gpt-oss-120b, gemma-4-31b, qwen3.5-122b-a10b, mistral-medium-3.5-128b.
Speed reference: diffusiongemma-26B-A4B (diffusion LLM — fast, expected weaker reasoning/tools).
Cross-cuts: gpt-oss-20b on **NPU vs GPU**; qwen3.6-27b on **LM Studio vs llama-swap** (backend overhead).

## Metrics
1. **Load-from-idle** (s) — wall-clock from global idle to first served token.
2. **TTFT** (s) — streaming; for reasoning models also first-reasoning-token (`ttft_any`).
3. **Prefill / decode** (tok/s) — server `timings` when present, else client-side; at ctx depths ~1K/16K/64K.
4. **Memory** — host unified RAM footprint at load (weights + pre-alloc KV) minus idle baseline;
   memory-vs-context curve = measured base + arch-computed KV(ctx) (validated against real high-ctx loads).
5. **Intelligence** — graded suite (math, logic, code write+debug, multi-step reasoning, instruction/
   format discipline, JSON-only, knowledge accuracy, long-context needle retrieval, agentic planning).
6. **Tool calling** (heaviest weight) — correct selection among many, valid JSON args, accurate arg
   extraction, no spurious calls on plain chat, parallel/multi-call, multi-turn (consume result→answer),
   error recovery, nested/typed schema adherence, prompt-injection resistance in tool results.

Identical prompts/sampling per model (temp fixed per phase). Eval suite hardened via a design workflow
(6 agent-archetype proposers → synthesis → adversarial gap-critic → finalize).

## Grading
Claude grades intelligence + tool-calling from captured transcripts (no GPU contention; higher quality
than a local judge), with a parallel grading **workflow** + adversarial verification of borderline calls.
Deterministic auto-checks (needle hit, tool name/args match, JSON validity) computed in-harness.

## Scoring weights (agent daily-driver)
Tool-calling 35% · Intelligence 30% · Decode+TTFT (interactivity) 20% · Memory/context headroom 10% ·
Load-from-idle 5%. Reported per-model + an overall rank, plus a "fits-with-other-services" practicality note.

## Nuggets & follow-up experiments (explicit goal, not a byproduct)
Beyond picking a winner, hunt cross-cutting patterns that generalize, then validate the best ones with
targeted extra runs (loop-until-dry / completeness-critic). Hypotheses the matrix is built to expose:
- **Backend efficiency on an identical model:** gpt-oss-20b on LM Studio-GPU vs Lemonade-NPU vs
  Lemonade-GPU(llama.cpp mxfp4); qwen3.6-27b on LM Studio vs llama-swap. If one backend/format is
  consistently faster, **run 1–2 more models in that config to confirm it generalizes** (Pass-2).
- **NPU frees the GPU:** if the NPU (FastFlowLM) runs a capable agent model acceptably, Hermes could
  live on the NPU while the 112GB GPU stays free for a heavy model → real concurrency win for a daily driver.
- **Format/quant effects on gfx1151:** mxfp4 vs Q4_K_M vs AWQ(vLLM) vs i1-imatrix vs MXFP4_MOE — speed
  and quality per format; flag the best price/quality format to standardize on.
- **Spec-decode/MTP payoff:** which models ship a draft/MTP head and how much it buys (Step-3.7 n=2 = +15%).
- **Reasoning-effort vs latency:** low/med/high reasoning TTFT and quality tradeoff; recommend a default.
- **Decode-vs-context scaling:** does tok/s collapse at 64K, and is the collapse backend-dependent?
- **Vulkan vs ROCm on Lemonade** (both installed) — quick A/B if a backend nugget appears.
Each confirmed nugget → a concrete "try this next" recommendation in the report.

## Deliverable
`/server/ai/strix-halo-club/reports/hermes-daily-driver-2026-06-18.md` — tables, ranked recommendation
(primary + fallback), recommended serving config per pick, and quality/perf tuning levers. Raw data +
transcripts under `bench-2026-06-18/raw/`.
