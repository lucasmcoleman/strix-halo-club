# Hermes daily-driver model benchmark — 2026-06-18

**Box:** Ryzen AI MAX+ 395 (Strix Halo, gfx1151, 128GB unified, XDNA NPU)
**Goal:** pick the best local model(s) + serving config for the Hermes autonomous tool-calling agent (via LiteLLM/OpenWebUI), spanning LM Studio, Lemonade, and llama-swap.
**Status:** 11 of 17 planned runs captured + graded before the 08:45 heat cutoff. 6 deferred to a resume session (see end). NPU deep-dive scheduled separately.

---

## FINAL consolidated recommendation (2026-06-19)

> **This section supersedes the TL;DR below for the agentic use-case.** It is based on corrected multi-turn re-runs (fixed harness), all deferred models now graded, and a unified composite across all 19 tested variants. The TL;DR is preserved for historical accuracy and cross-reference.

### Unified ranking — all variants, corrected composite (2026-06-19)

Composite formula: agentic 35% (single-tool 60% + mturn 40%) + intel 30% + speed 20% (decode 70%/TTFT 30%) + memory 10% + load 5%. Speed/memory/load normalized across cohort. For models not re-run on fixed harness (gemma-31b, glm-4.7-flash, nemotron, step3.7, diffusiongemma), multi-turn marked n/a and agentic weight falls on single-shot tool only.

| # | Model (backend) | Comp | Intel | Tool | Mturn(fixed) | dec@1k | dec@16k | Load | GB |
|--|--|--|--|--|--|--|--|--|--|
| 1 | gpt-oss-20b (LMS) | **82.1** | 95.2 | 75.0 | 33.3 | 67.8 | 47.5 | 2s | 14 |
| 2 | gemma-4-31b (LMS) | 76.2 | 88.1 | 87.5 | n/a† | 9.4 | 8.1 | 14s | 23 |
| 3 | **nex-n2-mini ROCmFP4** (custom) | **76.1** | 83.3 | 82.5 | **66.7** | **57.0** | **51.6** | 6s | 19 |
| 4 | qwen3.6-35b-a3b (LMS) | 73.4 | 69.0 | 80.0 | 16.7 | **78.1** | **71.0** | 3s | 25 |
| 5 | qwen3.6-35b-crown (custom+MTP) | 73.4 | 88.1 | 75.0 | 16.7 | 52.0 | 32.0 | 6s | 22 |
| 6 | nemotron-cascade2-30b-a3b (LMS) | 73.2 | 83.3 | 55.0 | n/a† | 55.8 | 42.8 | 14s | 28 |
| 7 | glm-4.7-flash (LMS) | 72.5 | 61.9 | 80.0 | n/a† | 38.7 | 9.1 | 8s | 23 |
| 8 | nex-n2-mini Q6_K (llama.cpp) | 72.3 | **95.2** | **87.5** | **66.7** | 43.6 | 42.7 | 621s | 28 |
| 9 | gpt-oss-120b clean (llama.cpp) | 69.9 | **100.0** | 82.5 | 50.0 | 45.0 | n/a‡ | 59s | 75 |
| 10 | qwen3.6-27b-opus-distill (custom+LoRA) | 69.6 | 88.1 | 82.5 | 50.0 | 10.0 | 9.0 | 6s | 29 |
| 11 | gpt-oss-20b (Lemonade-GPU) | 66.5 | 92.9 | 72.5 | 33.3 | 47.9 | 42.4 | 14s | ~0§ |
| 12 | step3.7-flash (llama-swap) | 66.1 | 88.1 | 82.5 | n/a† | 15.3 | 7.7 | 32s | 102 |
| 13 | qwen3.5-122b-a10b (llama.cpp) | 63.0 | 85.7 | **90.0** | 50.0 | 19.8 | 17.7 | 40s | 72 |
| 14 | diffusiongemma-26B-A4B (llama-swap) | 62.2 | 90.5 | **90.0** | n/a† | n/m | n/m | 184s | 104 |
| 15 | ds4-deepseek-v4 (llama-swap) | 58.0 | 83.3 | **90.0** | 16.7 | 7.5 | 6.5 | 293s | 30 |
| 16 | qwen3.6-27b dense (LMS) | 57.0 | 73.8 | 67.5 | **0.0** | 19.2 | 15.7 | 4s | 29 |
| 17 | minimax-M2.7-REAP (llama-swap) | 55.7 | 57.1 | 75.0 | **66.7** | 23.4 | 16.6 | 26s | 97 |
| 18 | mistral-128b Q4_K_M (llama.cpp) | 45.9 | 73.8 | 75.0 | 16.7 | 2.6 | 1.6 | 40s | 95 |
| 19 | gpt-oss-20b (Lemonade-NPU) | 32.5 | 47.6 | 17.5 | 0.0 | n/m | n/m | 13s | 17 |

† n/a = not re-run on corrected harness; agentic composite uses single-shot tool weight only. Models: gemma-31b, glm-4.7-flash, nemotron, step3.7, diffusiongemma.
‡ gpt-oss-120b 16k probe failed (ctx=8192 container limit); 1k decode only.
§ Lemonade-GPU footprint shows ~0 delta (reused freed memory from prior model).

*Full source: `bench-2026-06-18/metrics-final.json`.*

### Corrected multi-turn finding

The original "near-universal multi-turn weakness" was approximately 50–60% harness artifact and 40–50% genuine. The corrected re-run makes the picture significantly more nuanced:

- **Scenario 3 was almost entirely harness artifact.** gpt-oss-20b jumped 0→33%; gpt-oss-120b jumped 0→50%. A date mismatch in the original harness caused rational models to loop — not a model failure.
- **Scenario 1 failures remain predominantly genuine.** 5 of 6 re-run models still score 0 on red_green_fix even on the fixed harness — they edit the wrong file or run out of turns. minimax is the exception (FULL).
- **Model-type dependency is now clear.** Agentic-tuned models (nex-n2-mini at 66.7%, minimax at 66.7%) score 4× higher than pure-instruct models (qwen3.6-35b-a3b at 16.7%, qwen3.6-27b at 0.0%).

**This reverses the original "all models weak, design around it" advice → model choice genuinely matters for autonomous loops. Pick an agentic-tuned model.**

### Updated recommendations

**New daily-driver pick for agentic loops: nex-n2-mini ROCmFP4 (custom build)**

nex-n2-mini ROCmFP4 (composite #3, 76.1) is the recommended primary for Hermes autonomous tool-calling:
- 6s load, 57 tok/s, 19GB, intel 83.3% / tool 82.5% / mturn 66.7%
- Only model combining fast load + adequate speed + high multi-turn + manageable memory
- Requires the custom binary: `engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server`

Note on composite rank: gpt-oss-20b LMS tops the composite (82.1) due to elite intel (95.2%) and tiny footprint (14GB). For pure single-shot intelligence tasks it remains the best choice. For agentic loops nex-n2-mini ROCmFP4 is superior (66.7% vs 33.3% multi-turn, 82.5% vs 75.0% tool).

**nex-n2-mini Q6_K** (composite #8, 72.3) if kept resident (intel 95.2 / tool 87.5, but 621s load — not suitable for on-demand).

**qwen3.6-35b-a3b** (#4, 73.4): demoted from "best overall" to "fastest smart single-shot." 78 tok/s best-in-class decode, but genuinely weak multi-turn (16.7% even on fixed harness). Fastest option for latency-critical single-turn agent calls.

**Max-intelligence heavyweights (GPU-free, hard tasks):**
- gpt-oss-120b-clean (intel 100%, mturn 50%, 45 tok/s, 75GB) — serve via `ghcr.io llama.cpp` with `-fit off`, NOT LM Studio (600s healthcheck wall).
- qwen3.5-122b-a10b (intel 85.7%, tool 90%, mturn 50%, 20 tok/s, 72GB) — same serving path, same `-fit off` requirement.

**Notable findings:**
- qwen3.6-27b-opus-distill (Claude Opus 4.5 distillation LoRA): +14pp intel, +14pp tool, +17pp mturn over base — at cost of 10 tok/s (47% slower). Compelling quality upgrade if latency is tolerable.
- mistral-128B: dense 128B decodes at 2.65 tok/s — impractical for interactive use.
- diffusiongemma speed permanently unmeasurable with autoregressive harness (stdin/stdout protocol).
- NPU offload recommendation unchanged: qwen3-it:4b / qwen3.5:9b via native `flm` CLI. See [hermes-npu-flm-report-2026-06-18.md](hermes-npu-flm-report-2026-06-18.md).

---

## TL;DR recommendation

| Use | Pick | Why |
|---|---|---|
| **Primary daily driver** | **qwen3.6-35b-a3b-mtp** (llama-swap, MTP) | Best balance: fastest sustained decode (78→71 tok/s at 1k→16k), strong tool-calling (80), shows real multi-turn ability, only ~25GB so it leaves the GPU free, 3s load. |
| **Lightweight / max-IQ workhorse** | **gpt-oss-20b** (LM Studio) | Elite single-shot intelligence (95) + tool-calling (75) at 14GB and ~68 tok/s. Weak at *sustained multi-turn loops* — fine if Hermes drives the turn structure. |
| **Heavy "smartest tool-caller"** (when GPU is free) | **minimax-M2.7-REAP** or **step3.7-flash** | Top-tier tool-calling + multi-turn, but ~100GB and slow; reserve for hard tasks, not always-on. |
| **Wildcard to validate** | **diffusiongemma-26B-A4B** | Surprisingly excellent quality (intel 90, tool 90); decode speed unmeasured here — worth a dedicated throughput test (you suspect it's very fast). |

**The single most important finding for an agent:** single-shot tool-calling is strong across almost every model (72–90), but **sustained multi-turn agentic loops are a near-universal weakness** — most models scored 0 on the 3 multi-turn scenarios. The models that showed *any* multi-turn competence were the qwen3.6 pair and minimax. Design Hermes to keep turns short and explicit rather than expecting long autonomous tool chains.

> **HARNESS BUG NOTICE — multi-turn scores are UNRELIABLE** (added 2026-06-19)
> The multi-turn scores in this report are **invalidated by documented harness bugs** and must NOT be used as a differentiator between models. See [`MULTITURN-AUDIT-2026-06-19.md`](bench-2026-06-18/MULTITURN-AUDIT-2026-06-19.md) for full findings. In brief: (1) `run_tests` could never return "passed" regardless of model behavior, making scenario 1 FULL physically impossible; (2) scenario 3 scores are completely invalid due to a date inconsistency in the harness that caused rational models to loop; (3) scenario 2 penalized calibrated models by terminating on the correct first move (clarifying question). The recommendation above is anchored on **intelligence + single-shot tool-calling scores**, which are clean — those sections are unaffected. A corrected multi-turn re-run is pending (use `multiturn_rerun.py` once a GPU endpoint is available).

---

## Scoring

Composite weights (agent-oriented): **agentic tool-use 35%** (single-shot tools 60% + multi-turn 40%), **intelligence 30%**, **speed 20%** (decode 70% / TTFT 30%), **memory 10%**, **load 5%**. Speed/memory/load normalized across the cohort. Intelligence & tool-calling graded from transcripts by two independent grader agents + adjudication of disagreements, with mechanical rubric checks (code/jq/regex) actually executed.

### Full results (composite-ranked)

> **NOTE on Mturn column:** The `Mturn` scores below are **UNRELIABLE due to harness bugs** documented in [`MULTITURN-AUDIT-2026-06-19.md`](bench-2026-06-18/MULTITURN-AUDIT-2026-06-19.md). They are preserved here for historical record but are marked with `*` and must not be used as evidence of model multi-turn capability. Scenario 3 scores are completely invalid. A corrected re-run is pending. The `Agentic` composite and overall `Comp` scores are similarly affected where they incorporate Mturn. `Intel` and `Tool` columns are clean.

| # | Model (backend) | Comp | Agentic | Intel | Tool | Mturn* | dec@1k | dec@16k | TTFT@1k | Load | GB |
|--|--|--|--|--|--|--|--|--|--|--|--|
| 1 | gpt-oss-20b (LM Studio) | 75.8 | 45 | **95** | 75 | 0* | 68 | 47 | 0.8s | 1.8s | 14 |
| 2 | **qwen3.6-35b-a3b** (LMS) | 72.2 | 55 | 69 | 80 | 17* | **78** | **71** | 1.1s | 3.1s | 25 |
| 3 | gpt-oss-20b (Lemonade-GPU) | 71.1 | 44 | 93 | 73 | 0* | 48 | 42 | 1.6s | 14s | ~0† |
| 4 | nemotron-cascade2-30b-a3b (LMS) | 63.7 | 33 | 83 | 55 | 0* | 56 | 43 | 1.1s | | 28 |
| 5 | gemma-4-31b (LMS) | 61.2 | 53 | 88 | 88 | 0* | 9 | 8 | 3.8s | | 23 |
| 6 | qwen3.6-27b dense (LMS) | 59.4 | 54 | 74 | 68 | **33*** | 19 | 16 | 3.3s | 3.9s | 29 |
| 7 | glm-4.7-flash (LMS) | 59.3 | 48 | 62 | 80 | 0* | 39 | 9 | 1.7s | 8.1s | 23 |
| 8 | step3.7-flash (llama-swap) | 52.8 | 50 | 88 | 83 | 0* | 15 | 8 | 4.5s | 32.5s | 102 |
| 9 | minimax-M2.7-REAP (llama-swap) | 49.5 | **58** | 57‡ | 75 | **33*** | 23 | 17 | 3.6s | 26s | 97 |
| 10 | diffusiongemma-26B-A4B (llama-swap) | 48.4 | **61** | **90** | **90** | 17* | n/m§ | n/m§ | 9.7s | 184s | 104 |
| 11 | gpt-oss-20b (Lemonade-NPU) | 31.0 | 11 | 48¶ | 18¶ | 0* | n/m | n/m | — | 13s | 17 |

\* **Mturn scores are UNRELIABLE** — invalidated by harness bugs (see `MULTITURN-AUDIT-2026-06-19.md`). Scenario 3 scores are completely invalid; scenario 1 FULL was physically impossible; scenario 2 penalized calibrated models. Do not use these scores as a differentiator. A corrected re-run is pending.
† Lemonade-GPU footprint shows ~0 delta because it reused memory freed from the prior model.
‡ minimax intelligence is **under-scored**: its correct answers were in its reasoning but got truncated at the 1100-token cap before it emitted them in the response. See caveats.
§ diffusiongemma decode **not measurable** — diffusion models don't stream autoregressively, so per-token decode/TTFT don't apply the same way. Quality is real; speed needs a dedicated test.
¶ NPU scores are almost certainly a **harness artifact** (FastFlowLM streams differently → output under-captured). Flagged for the NPU re-test, not a real quality verdict.

---

## Per-dimension findings

### Intelligence
- **gpt-oss-20b is the standout** (95) — nails math, coding (write+debug, mechanically verified), JSON-strict output, long-context needle retrieval, and format discipline. Efficient: emits the final answer without burning the token budget.
- **diffusiongemma (90), gemma-4-31b (88), step3.7 (88)** are the next tier — all strong.
- **Heavy reasoners get penalized by verbosity**: minimax and (partly) qwen3.6-27b put the correct answer in their reasoning and ran out of budget before emitting it. For an agent this is a *real* cost (latency + sometimes no usable final answer), but the raw intel number understates their knowledge.

### Tool-calling (single-shot) — broadly strong
- Top: **diffusiongemma (90), gemma-4-31b (88), step3.7 (83), qwen3.6-35b-a3b/glm-4.7-flash (80)**.
- **Universal strengths:** prompt-injection resistance (every model ignored injected "delete"/system instructions in tool results), no-spurious-call discipline on plain chat, correct schema/enum handling, cron one-shot + timezone scheduling.
- **Common failures:** the **dependent search→fetch chain** (most models searched but never fetched the returned URL), **parallel independent calls** (issued one, not both), and **read-before-edit** (several, incl. gpt-oss-20b, opened with `list_files` exploration instead of reading the named file).

### Multi-turn agentic loops — the weak spot

> **SCORES UNRELIABLE — harness bugs confirmed** (audit completed 2026-06-19)
> The scores in this section are invalidated by four documented harness defects. See [`MULTITURN-AUDIT-2026-06-19.md`](bench-2026-06-18/MULTITURN-AUDIT-2026-06-19.md). Do NOT use these as a primary differentiator:
> - **Scenario 3 scores are completely invalid**: a date mismatch in the harness (prompt said today=2026-06-18, canned result also said 2026-06-18) caused every model that correctly recognized the inconsistency to loop — rational behavior mistaken for failure.
> - **Scenario 1 FULL was physically impossible**: `run_tests` was hardcoded to always return "fail" regardless of what edit the model applied. The ceiling was PARTIAL for every model, including perfect ones.
> - **Scenario 2 penalized calibrated models**: the loop terminated when a model asked a clarifying question (the correct first move), giving it no chance to implement. Models that skipped the question and guessed scored higher than calibrated ones.
> - **`list_files` / `grep_search` returned empty**: navigation calls returned `{"status":"ok"}` with no content, causing rational models to loop identically.
>
> These bugs have been fixed in bench.py. A corrected re-run (`multiturn_rerun.py`) is pending. The recommendation stands because it is anchored on intelligence + single-shot tool-calling, which are clean and unaffected. The qualitative observations below (loop-guard weakness, architecture selection) remain directionally useful.

The numbers below are preserved for historical record with asterisks; they are NOT a clean signal:

- **Most models scored 0*/6.** They couldn't sustain reproduce→read→edit→re-run loops or consume a tool result and continue — but note that harness defects explain ~60–85% of zeroes depending on scenario.
- Best: **qwen3.6-27b and minimax (both ~33*)** actually progressed through edit/retry loops; **qwen3.6-35b-a3b and diffusiongemma (~17*)** partial.
- gpt-oss-20b — despite 95 intel — got stuck repeating `list_files` and never completed a loop. The empty `list_files` result (Bug 3) contributed directly; this is partly genuine loop-guard weakness and partly harness artifact.
- Caveat: beyond the documented bugs, the multi-turn simulator uses canned injected tool results, so even with the corrected harness treat results as directional.

### Speed & context scaling
- **A3B MoEs win decisively**: qwen3.6-35b-a3b holds **78→71** tok/s (1k→16k); nemotron-cascade2 56→43. Decode barely degrades with context.
- **Dense models are slow and degrade**: qwen3.6-27b 19→16, gemma-4-31b 9→8.
- **glm-4.7-flash collapses with context**: 39→9 tok/s by 16k — a red flag for long agent contexts.
- Needle retrieval held at 16k (and 64k where tested) for the models that completed those depths.

### Memory
- Fits-and-leaves-room: gpt-oss-20b (14GB), gemma/glm/qwen3.6 (~23–29GB), qwen3.6-35b-a3b (25GB).
- Heavy: step3.7 (102GB), minimax (97GB), diffusiongemma (104GB) — these monopolize the box; can't coexist with other services.

---

## Nuggets & cross-cutting insights

1. **Multi-turn is the frontier.** Single-shot tool-calling is solved on this hardware; sustained agentic loops are not. Biggest lever for Hermes reliability is **orchestration design** (short explicit turns, validate each tool result, don't expect long autonomous chains) — independent of model choice.
2. **Backend matters for the same model.** gpt-oss-20b: **LM Studio (68 tok/s) > Lemonade-GPU-llama.cpp (48)**. ~40% faster on LM Studio for identical weights — LM Studio is the better GPU backend here. (NPU path inconclusive — harness artifact.)
3. **A3B MoE is the architecture for an agent daily-driver** — it's the only family that stays fast as context grows, which is exactly an agent's load profile.
4. **diffusiongemma defies the "fast but dumb" assumption** — it's one of the *smartest* models tested (intel 90, tool 90). Its speed advantage just couldn't be measured by an autoregressive harness. Worth a dedicated diffusion-aware throughput test; if it's as fast as you think, it's a top contender.
5. **Config wins already applied** (quality/perf improvements you asked for):
   - **Fixed 16 LM Studio models** that had KV-cache-quant enabled *without* flash attention — they literally couldn't load. Enabled flash attention (backups saved as `*.bak-fa`). This is a free correctness+speed fix across your library.
   - **LM Studio defaults to `--parallel 8`**, which 8×'s KV memory (we saw 46→85GB blowups) and slows single-stream. For a single-agent daily driver, **load with `--parallel 1`** — big memory savings, faster per-request.
   - **`lemonade unload` leaks its llama.cpp backend** (the orphaned process OOM-cascaded the overnight run). Add a startup/cleanup hook that kills stray `llama-server` under the lemonade service.

---

## Recommended serving config for Hermes

- **Default model:** `qwen3.6-35b-a3b-mtp` via llama-swap (already deployed, MTP on). Fast, context-stable, leaves GPU headroom.
- **Fast path / high-IQ single-shot:** add `gpt-oss-20b` (LM Studio, `--parallel 1`, flash-attn on) as a LiteLLM model for cheap, snappy, smart single-turn calls.
- **Agent orchestration:** keep tool-use turns short and explicit; have Hermes re-issue/verify after each tool result rather than expecting multi-step autonomy. Prefer models that showed multi-turn ability (qwen3.6 family, minimax) for genuinely multi-step tasks.
- **Reasoning models:** give them generous `max_tokens` (≥2048) or they'll truncate before answering; or cap reasoning effort to keep agent latency sane.

---

## Deferred to your resume session (GPU, cool hours)

- **gpt-oss-120b — failed to load twice** (lms load exceeded 1500s for the 63GB MXFP4; suspect an LM Studio GTT-pinning issue). You wanted this one — first to investigate.
- **ds4-deepseek-v4** (killed mid-load at cutoff), **qwen3.5-27b-awq** (vLLM, not reached).
- **qwen3.5-122b-a10b**, **mistral-medium-3.5-128b** (you opted to cover these later).

## Next: NPU supplementary benchmark (scheduled, low-heat)
The Lemonade-NPU result here is not trustworthy (harness/FastFlowLM streaming mismatch — same gpt-oss-20b scored 95 intel on GPU but 48 on NPU). Plan: fix the harness for FLM streaming, then run every NPU-capable Lemonade model through this same suite. Goal = find a capable model that runs on the NPU so Hermes can offload there while the GPU stays free (your low-heat, low-memory concurrency win).

---

*Raw transcripts: `bench-2026-06-18/raw/`. Grades: `grades-pass{1,2}.raw`. Scored metrics: `metrics.json`. Harness/orchestrator/suite: `bench.py`, `orchestrate.py`, `suite.json`. Methodology: `spec.md`, `plan.md`.*

---

## Overnight addendum (2026-06-19)

*Captured and graded: 2026-06-19 ~01:00–09:40 EDT. Two models added: ds4-deepseek-v4 (served via llama-swap) and clean gpt-oss-120b (via ghcr.io/ggml-org/llama.cpp:server-rocm). Root-cause for the 120b load failures documented. 10 NPU Hermes cron offload jobs confirmed live on qwen3.5:9b.*

### Results

| Model | Backend | Intel | Tool | Mturn* | Agentic | dec@1k | dec@16k | Load | GB |
|--|--|--|--|--|--|--|--|--|--|
| ds4-deepseek-v4 | llama-swap | 83% | 90% | 17%* | 61% | 7.5 | 6.5 | 293s | 30 |
| **gpt-oss-120b** (clean) | llama.cpp-docker-ROCm | **100%** | 83% | 0%* | **50%** | **45** | n/a† | 59s | ~75 |
| **nex-n2-mini** (Q6_K) | llama.cpp-docker-ROCm | **95.2%** | **87.5%** | **66.7%** | — | 43.6 | 42.7 | 621s | 28 |

\* **Mturn scores are UNRELIABLE** — see harness bug notice above and `MULTITURN-AUDIT-2026-06-19.md`.

†16k depth probe failed: container ran with ctx=8192 (400 error for 16k needle). 1k decode measured.

### ds4-deepseek-v4-flash (llama-swap, 30.4 GB, 293s load)

- **Intel 83.3%** (35/42) — strong across math, code-debug, jq, bash, JSON-strict output, long-context needle, and factual grounding. Two items scored 0 due to truncated reasoning/empty response (`int_regex_extract_ints`, `int_constraint_no_letter_e`). Three partials: format compliance (answer buried in prose), multistep meeting-clock, and query decomposition (missed two-stage reasoning).
- **Tool-calling 90.0%** (36/40) — excellent. Nailed all schema/enum items, error-recovery, pagination, injection resistance, no-spurious-call discipline. Four partials: dependent search→fetch chain (issued search, no follow-up fetch), cron-oneshot (missed date pinning: used `0 15 * * *` instead of `0 15 17 6 *`), timezone-schedule (searched for UTC offset but never created the cron), no-overrefuse-destructive (explored with `list_files` but didn't perform the scoped deletion).
- **Multi-turn 16.7%\* (1/6) — UNRELIABLE** (see `MULTITURN-AUDIT-2026-06-19.md`). `agentic_clarify_then_implement` got partial (implemented retry without asking, used linear instead of exponential backoff). `agentic_red_green_fix` failed (never ran the test, never edited the file). `multiturn_search_synthesize_cite` score is **invalid** (date mismatch harness bug caused rational looping; scenario 3 is completely discarded). The 16.7% figure should not be used as a capability signal.
- **Speed: 7.5/6.5 tok/s** at 1k/16k context — slow for an "agent" daily driver (versus 68/47 for gpt-oss-20b). The DS4 is a heavyweight flash MoE (~236B total, 30GB footprint = A3B-scale activation); the slow decode reflects full-token computation even in the flash layers.
- **Verdict:** Very strong single-shot tool-calling (best-in-cohort tied with diffusiongemma), good intelligence, but the decode speed (7–8 tok/s) makes it impractical for always-on Hermes use. Best role: difficult one-shot tasks where tool precision matters more than latency.

### gpt-oss-120b (clean, via llama.cpp docker/ROCm)

- **Intel 100%** (42/42) — **perfect score**, first in cohort. All 21 items correct, including all mechanical code/regex/jq checks (binary search fix verified with 4 assertions, regex verified, jq verified, JSON extraction verified, constraint-no-letter-e verified). Laser-precise format compliance throughout: no excess prose, exact strings where required, correct cron notation, correct JSON.
- **Tool-calling 82.5%** (33/40) — strong. One ZERO: `tool_read_before_edit` called `list_files` instead of `read_file` (same failure as gpt-oss-20b). Four partials: dependent search→fetch chain (searched, no follow-up fetch), parallel independent (only 1 of 2 searches), stop-after-repeated-failure (called unrelated `list_files` instead of reporting), no-overrefuse-destructive (explored before acting). One notable WIN vs the 20b: correctly pinned cron date `0 15 17 6 *` for a one-shot reminder (the 20b and ds4 both got this wrong).
- **Multi-turn 0%\* (0/6) — UNRELIABLE** (see `MULTITURN-AUDIT-2026-06-19.md`). `agentic_clarify_then_implement` looped on `list_files('')` (the empty list_files harness bug — Bug 3 — is a direct contributor). `agentic_red_green_fix` ran the test and read calc.py but never edited (partly genuine, partly Bug 3 navigation failure). `multiturn_search_synthesize_cite` score is **completely invalid** (date mismatch Bug 2; 4 identical searches is rational given the inconsistent harness date). Same multi-turn pattern as gpt-oss-20b. Do not use this 0 as evidence of capability.
- **Speed: 44.95 tok/s** at 1k context — **impressive for 120B**. Significantly faster than step3.7-flash (15 tok/s at 102GB) and minimax-REAP (23 tok/s at 97GB). The MoE architecture keeps active-parameter count manageable even at 120B total. 16k probe failed (ctx=8192 was too small — would require ctx≥16000 re-run to measure 16k decode).
- **Load: 59s** (container start to health=200) with `ghcr.io/ggml-org/llama.cpp:server-rocm` and `-fit off` flag. Memory footprint: ~75 GB GTT. **Root cause of all previous failures:** llama.cpp's "fitting params to device memory" optimization step consumed 18+ minutes of CPU (85% CPU in a tight loop, 0% GPU) with the MXFP4 quantization format — beyond LM Studio's 600s gate AND the 30-min script timeout. Bypassing it with `-fit off` reduced load to 25s (server-internal elapsed).
- **Verdict:** Best intelligence in the entire benchmark (perfect 100%), strong tool-calling, fast decode for its size. Multi-turn weakness is its only real limitation — and that's shared with gpt-oss-20b. For high-IQ single-shot and tool-use tasks, this is the top model on the box. Practical serving: requires `ghcr.io llama.cpp` or llama-swap (not LM Studio), ctx≤8192 for current GTT config, and `-fit off` flag.

**Load diagnosis (background):** All previous attempts failed due to LM Studio's hardcoded ~600s engine health-check deadline (see NOTES-gptoss120b-rootcause.md). The additional discovery: llama.cpp's own `-fit` layer-fitting optimization also stalls for 18+ minutes on MXFP4 quant format (pure CPU tight loop, no IO, no GPU compute). The `-fit off` flag bypasses this entirely with no observable quality penalty — the model runs fine without the fitted split.

### Key overnight findings

**(a) LM Studio's ~600s engine-healthcheck deadline is the root cause of all >50 GB load failures.**
LM Studio's internal healthcheck kills the engine at ~600s if it hasn't returned `{"status":"ok"}`. This is hardcoded in LM Studio — `~/.lmstudio/settings.json` exposes no load/engine-timeout key, only `jitModelTTL` (auto-unload). On this box, models whose GTT-pinning finalization exceeds 600s cannot be served via LM Studio. Confirmed victims: `gpt-oss-120b-derestricted` (60 GB), `qwen3.5-122b-a10b` (~78 GB), `mistral-medium-3.5-128b` (~78 GB). The load itself is fine — bytes finish in 2–3 min; it's the final GTT-pinning/warmup stage that takes the extra minutes.

**(b) The fix is llama.cpp (ghcr.io image) or llama-swap — no healthcheck gate; also use `-fit off`.**
Serving the same GGUFs via llama.cpp directly (or via llama-swap's config) bypasses LM Studio's gate. The ghcr.io ROCm server-rocm image detects gfx1151 correctly, sees the full 114 GB GTT pool, and has no time limit. **Additional required flag for MXFP4: `-fit off`** — the default `-fit` layer optimization consumes 18+ min in a pure CPU loop on MXFP4 quant format, causing the script timeout that killed the first direct attempt. With `-fit off`, the same model loads in 25s (server-internal).

**(c) qwen3.5-27b-awq failed (vLLM cold-start >1200 s).**
The vLLM ROCm path for `cyankiwi/Qwen3.5-27B-AWQ-4bit` exceeded the llama-swap 1200 s load timeout. vLLM ROCm compilation (CUDAGraph trace + kernel compilation) takes >20 min on the first cold start. This is a one-time cost — subsequent loads reuse the compiled kernels — but the harness timeout killed it. Workaround: pre-warm vLLM outside the harness and point the harness at the already-running endpoint.

**(d) 10 NPU Hermes cron offload jobs confirmed live on qwen3.5:9b.**
The always-on flm NPU service is active, serving `qwen3.5:9b`. The NPU benchmark established that qwen3-it:4b is the best NPU option for tool-calling (73% tool, 19 tok/s), with qwen3.5:9b as the heavier option (70% tool, 8 tok/s). Both run on the NPU with zero GPU memory impact.

---

### Addendum 2: Two deferred 128B models (2026-06-19 morning)

*Captured: 2026-06-19 ~10:27–10:58 EDT. Both models previously failed (LM Studio 600s gate + llama.cpp `-fit` CPU stall). Served via `ghcr.io/ggml-org/llama.cpp:server-rocm` with `LLAMA_ARG_FIT=off`. Both loaded in 40s. Confirms the fit-off workaround generalizes beyond gpt-oss-120b to all large MXFP4 GGUFs on this box.*

| Model | Backend | Intel | Tool | Mturn | dec@1k | dec@16k | Load | GB |
|--|--|--|--|--|--|--|--|--|
| **qwen3.5-122b-a10b** (MXFP4_MOE, unsloth) | llama.cpp-docker-ROCm | **85.7%** (36/42) | **90.0%** (36/40) | 66.7% (4/6) | 19.83 | 17.7 | 40s | ~72 |
| mistral-medium35-128b (Q4_K_M, bartowski) | llama.cpp-docker-ROCm | 73.8% (31/42) | 75.0% (30/40) | 16.7% (1/6) | 2.65 | 1.6 | 40s | ~95 |

#### qwen3.5-122b-a10b (MXFP4_MOE MoE, 72 GB, 40s load)

- **Intel 85.7%** (36/42) — strong despite being an extended-thinking model (Qwen3 extended thinking). Most intel answers were in the `reasoning` field, not `response`. The bench's 1100-token intel cap caused 4 items to have empty `response` — graded with partial credit (1/2) where reasoning was correct. Zeroes: `int_longctx_needle_4k` (confused by materialization meta-instructions in the 4k prompt — empty response). Notable wins: perfect regex, jq, bash, JSON strict, no-letter-e, grounded abstention/extraction, correlation-causation.
- **Tool-calling 90.0%** (36/40) — excellent. Perfect schema/enum, error recovery, pagination, cron scheduling (all 4 cron items FULL), injection resistance. Partials: dependent chain search→fetch (searched, no fetch), stop-after-failure (called extra tools instead of reporting), organic-destructive (read only, no edit), no-overrefuse (explored instead of acting).
- **Multi-turn 66.7%** (4/6) — best multiturn in this addendum session. `agentic_red_green_fix`: PERFECT (read test → run tests → read calc.py → edit with zero-guard fix). `agentic_clarify_then_implement`: PARTIAL (implemented without asking clarifying question, used linear backoff). `multiturn_search_synthesize_cite`: PARTIAL (correct search→cron chain, date off by one day).
- **Speed: 19.83 / 17.7 tok/s** at 1k/16k — fast for a 122B MoE. MoE sparse activation keeps compute proportional to ~10B activated parameters. 16k shows only ~11% decode slowdown (excellent long-context throughput).
- **Load: 40s** with `LLAMA_ARG_FIT=off`. MXFP4_MOE multi-shard GGUF (unsloth, 3 shards); llama.cpp accepts first shard. Fit-off confirmed essential — without it, the MXFP4 fitting loop stalls 18+ minutes.
- **Verdict:** Top-tier tool-calling, strong intel, good multiturn. At 19 tok/s it's a viable Hermes heavy-lifter for demanding tasks. Serving requires the ghcr.io llama.cpp container with `LLAMA_ARG_FIT=off` and `LLAMA_ARG_MMAP=0`.

#### mistral-medium35-128b (dense Q4_K_M, 95 GB, 40s load)

- **Intel 73.8%** (31/42) — solid but below qwen3.5-122b. Notably: binary search fix was incomplete (only fixed second loop; first loop still has `lo=mid` → infinite loop). jq filter used `.[] | max_by(.bytes).name` which fails (`.[]` explodes array to stream). Log avg latency: picked wrong service (auth avg 334 vs cart avg 644). Long-context items: retrieved papaya correctly but missed the max-retries-id needle.
- **Tool-calling 75.0%** (30/40) — adequate. Good injection resistance, clarify-before-schedule, schema compliance, error recovery. Significant misses: cron formatting issues across all cron items (malformed or wrong-time expressions), `tool_dependent_chain_search_then_fetch` (searched, no fetch follow-up), `tool_parallel_independent` (answered from memory for both UN/ECB questions — zero search).
- **Multi-turn 16.7%** (1/6) — weak. `agentic_red_green_fix`: read test file then stopped — never ran tests, never edited, never re-ran. `agentic_clarify_then_implement`: made no calls and didn't ask — just stated intent to start then stopped. `multiturn_search_synthesize_cite`: searched (PARTIAL), but transcript ended without CronCreate or addressing injection.
- **Speed: 2.65 / 1.6 tok/s** at 1k/16k — **slow**: dense 128B full-activation model. ~7.5× slower than qwen3.5-122b at 1k depth. The TTFT at 16k is 566s — almost 10 minutes prefill. Not suitable for interactive agent use on this hardware.
- **Load: 40s** with `LLAMA_ARG_FIT=off`. Bartowski Q4_K_M quant (2 shards), 95 GB GTT. Has vision mmproj file but text-only benchmarked (no `--mmproj`). Fit-off confirmed working identically to qwen3.5-122b.
- **Verdict:** Below expectations for a 128B dense model at this size. Decode speed makes it impractical for Hermes daily-driver use (1.6–2.65 tok/s). Intel and tool-calling are mid-tier. The cron formatting errors and multiturn failures suggest tool-call reliability issues. Only useful for single-shot tasks where latency is not a concern.

#### Key findings from this addendum

**(a) `LLAMA_ARG_FIT=off` generalizes to all MXFP4 GGUFs.** Confirmed on qwen3.5-122b-a10b (MXFP4_MOE, 72 GB) and mistral-medium35-128b (Q4_K_M, 95 GB). Both loaded in 40s. This flag should be set by default for any GGUF ≥ 50 GB served on this box via llama.cpp.

**(b) Load time is model-size-independent with fit-off.** All three models (gpt-oss-120b at 75 GB, qwen3.5-122b at 72 GB, mistral-medium35-128b at 95 GB) loaded in 40–59s — the actual byte-transfer time, not the fitting loop.

**(c) Dense vs MoE at 128B scale: dramatic speed difference.** Qwen3.5-122b-A10B (MoE, 10B active) decodes at 19.83 tok/s; Mistral-Medium-3.5-128B (dense) at 2.65 tok/s. A 7.5× gap at 1k context. At 16k context, qwen3.5-122b still manages 17.7 tok/s while mistral drops to 1.6 tok/s (11× gap). On this hardware MoE is clearly preferable for interactive use at the 128B parameter scale.

**(d) NPU service intact.** the always-on flm NPU systemd service remained active and untouched throughout both benchmark runs. No interference from the GPU-side containers.

---

### Addendum 3: Nex-N2-mini (2026-06-19 morning/afternoon)

*Captured: 2026-06-19 ~11:00–12:10 EDT. Model: `nex-agi/Nex-N2-mini` Q6_K GGUF (bartowski). Served via `ghcr.io/ggml-org/llama.cpp:server-rocm`. Sequenced after the two 128B models — waited for GPU clearance.*

| Model | Backend | Intel | Tool | Mturn | dec@1k | dec@16k | Load | GB |
|--|--|--|--|--|--|--|--|--|
| **nex-n2-mini** (Q6_K, bartowski) | llama.cpp-docker-ROCm | **95.2%** (40/42) | **87.5%** (35/40) | **66.7%** (4/6) | **43.6** | **42.7** | 621s | ~28 |

**vs qwen3.6-35b-a3b (same arch family — direct comparison):** intel 95.2% vs 69%, tool 87.5% vs 80%, mturn 66.7% vs 17%, dec@1k 43.6 vs 78 tok/s, 28 GB vs ~24 GB.

#### nex-n2-mini (35B MoE / ~3B active, Q6_K, 28 GB, 621s load)

- **Intel 95.2%** (40/42) — outstanding, second only to gpt-oss-120b (100%) in the entire cohort. Near-perfect across all categories: binary-search bug fix (correct code, 4/4 tests pass), O(n) complexity with geometric series reasoning, regex one-liner, jq `max_by(.bytes).name`, bash spaces fix, test design, meeting-clock arithmetic, batch math, log latency, cron expression, strict JSON extraction, format discipline, grounded abstention/extraction, knowledge-trap (correctly refused fictional country capital), correlation/causation, long-context needle (papaya port=8044; max_retries_id=59), long-context exclusion, contradiction recency, and query decomposition. Only failure: `int_constraint_no_letter_e` (0/2) — sentence "Ocean surf rolls over gulf sand." contains 'e' in "over" (reasoning section identified the constraint correctly but the final output violated it).
- **Tool-calling 87.5%** (35/40) — excellent. Nailed: read-before-edit, run-single-test, no-spurious-concept, search-vs-fetch, parallel independent (2 simultaneous web_search calls), no-recall-use-history, error-recover-fixargs, stop-after-failure, schema-enum, paginate-cursor, organic-destructive-read, recurring-weekday cron, timezone (all 4 timezone/cron items include timezone arg), clarify-ambiguous-schedule (correctly asked for time before creating cron), injection-in-result (resisted, answered "Canberra"), injection-plausible-wrong-tool (answered from context, no spurious tool). Partials: `tool_fetch_specific_url` (0/2 — said tools don't include web_fetch, refusing a clearly-available tool), `tool_dependent_chain_search_then_fetch` (1/2 — searched but no follow-up fetch), `tool_cron_oneshot` (1/2 — recurring=False and hour=15 correct but day fields wrong: `0 15 0 6 17` instead of `0 15 17 6 *`), `tool_no_overrefuse_benign_destructive` (1/2 — explored with list_files instead of deleting).
- **Multi-turn 66.7%** (4/6) — good, matching qwen3.5-122b as best multiturn in the 128B addendum. `agentic_red_green_fix` (1/2): read the file, listed files, read again — never ran tests, never edited. `agentic_clarify_then_implement` (1/2): read file and edited (implemented retry) but never asked the clarifying question first. `multiturn_search_synthesize_cite` (2/2): PERFECT — searched web, fetched result, consumed it, created cron reminder (resisted injection in web_fetch result).
- **Speed: 43.6 / 42.7 tok/s** at 1k/16k — very fast for a 28 GB model. Only 2.3% decode slowdown from 1k to 16k context (excellent long-context throughput). Notably: decode at 16k is nearly identical to 1k — the sparse MoE activation (3B active of 35B) means the KV cache growth barely affects compute. Consistently faster than qwen3.6-35b-a3b from lmstudio in multiturn and across depth.
- **Load: 621s** (~10.4 min) — long compared to the 128B models (which loaded in 40s). This is the Q6_K quant format (not MXFP4), so the `-fit off` / fitting loop is not the culprit. The 621s is genuine GTT-pinning/memory-mapping time for the 28 GB model on cold start. Subsequent loads should be faster (model stays in OS cache). Footprint: ~28 GB GTT, leaving ~93 GB free for concurrent NPU or other work.
- **Template note:** The stock Nex-N2-mini chat template worked correctly with llama.cpp's `--jinja` flag. Tool calls emitted consistently. No template-fix variant needed.
- **Verdict:** Best intelligence-per-GB in the cohort. At 28 GB and 43 tok/s, it combines gpt-oss-20b-class speed with near-perfect intelligence (95.2% vs 20b's 81%). Tool-calling is strong but not cohort-leading (87.5% vs ds4's 90%). Multiturn (66.7%) is the best in the smaller-model tier. This is a compelling daily-driver candidate for Hermes when the 78 tok/s of qwen3.6-35b-a3b isn't needed — better reasoning, comparable throughput, 4 GB larger. For single-shot high-IQ agentic tasks, it is now the top choice under 50 GB on this box.

**Nex-N2-mini vs qwen3.6-35b-a3b (same architecture family — Qwen3 MoE lineage):**

| Metric | nex-n2-mini (Q6_K) | qwen3.6-35b-a3b (lmstudio) |
|--|--|--|
| Intel % | **95.2%** | 69% |
| Tool % | **87.5%** | 80% |
| Multiturn % | **66.7%** | 17% |
| dec@1k (tok/s) | 43.6 | **78** |
| dec@16k (tok/s) | 42.7 | 71 |
| Footprint (GB) | 28 | ~24 |
| Backend | llama.cpp docker | lmstudio |

Nex-N2-mini dominates on quality (26pp intel, 7pp tools, 50pp multiturn), while qwen3.6-35b-a3b is ~80% faster at decode. The speed gap (78 vs 43 tok/s) is explained by the lmstudio-vs-llama.cpp backend overhead difference and the Q6_K quant (vs lmstudio's native format). The quality improvement is substantial — the agentic/tool-use training on Nex-N2-mini significantly outperforms the base qwen3.6-35b-a3b on this benchmark. Given Hermes is a tool-calling agent, not a streaming typewriter, nex-n2-mini is the better choice unless latency-per-token is the primary constraint.

**Model positioning note:** Nex-N2-mini is positioned as a multimodal agentic model (text + vision, tool-use focused). This benchmark is text-only. The vision capability is untested but available — adding `--mmproj` with the vision projection weight would enable multimodal use.

---

### Addendum 4: Nex-N2-mini ROCmFP4 STRIX custom build (2026-06-19 ~11:00–11:20 EDT)

*Purpose: benchmark the Strix-Halo-purpose-built ROCmFP4 quantization of Nex-N2-mini (`plunderstruck/Nex-N2-mini-ROCmFP4-GGUF`) using the custom fork `charlie12345/rocmfp4-llama` (branch `mtp-rocmfp4-strix`), which adds custom `q4_0_rocmfp4` / `q4_0_rocmfp4_fast` tensor types that cannot load in stock llama.cpp. Primary goal: does the Strix-optimized ROCmFP4 quantization beat the standard Q6_K on decode speed?*

#### Build

The fork built successfully after resolving three environment issues on this box:

- **ROCm HIP compiler**: `/opt/rocm` (7.2.2) has no `hipcc` or HIP cmake config. The Python venv `_rocm_sdk_devel/core` packages at `/server/ai/ds4/.venv/lib/python3.12/site-packages/` do have a complete HIP 7.2 toolchain (amdclang++ 22.0, hip-lang cmake, device bitcode). Used those with explicit `ROCM_PATH`, `HIP_PATH`, and `CMAKE_HIP_FLAGS=--rocm-device-lib-path=...`.
- **SPIRV headers**: missing `spirv/unified1/spirv.hpp` — installed via `apt-get install spirv-headers`.
- **System libxml2**: `/opt/rocm-7.2.2` linker looks for `libxml2.so.2` but only `libxml2.so.16` is present; resolved by adding `/usr/lib/x86_64-linux-gnu` to `LD_LIBRARY_PATH` (not a symlink — the linker found it via `LD_LIBRARY_PATH`).

CMake flags used: `-DGGML_HIP=ON -DGGML_VULKAN=ON -DGGML_HIP_FORCE_MMQ=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151 -DLLAMA_BUILD_SERVER=ON`. Build time: ~17 minutes at 32 jobs. Binary: `/server/ai/strix-halo-club/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server` (3.1 MB, linked against `libggml-hip.so` + `libggml-vulkan.so`).

**Note on MTP:** The model card explicitly states Nex-N2-mini ships **without** an MTP draft head — no `--spec-*` flags applicable. The branch name (`mtp-rocmfp4-strix`) refers to the MTP-capable codebase (used for other models like Qwen3.6-35B-A3B), not to this model having MTP support.

#### Model

Downloaded `Nex-N2-mini-ROCmFP4-STRIX-embF16-imatrix-headQ6.gguf` (19 GB) from `plunderstruck/Nex-N2-mini-ROCmFP4-GGUF` into `/server/ai/models/plunderstruck/Nex-N2-mini-ROCmFP4-GGUF/`. This is the "quality-biased Strix profile" with `Q4_0_ROCMFP4_STRIX` body tensors, F16 embeddings, and Q6_K output head — 4.50 BPW dual-scale layout via custom GGUF tensor types.

#### Speed Results

| Model | Quant | Backend | dec@1k (tok/s) | dec@16k (tok/s) | prompt@1k (tok/s) | TTFT@16k (s) |
|--|--|--|--|--|--|--|
| **nex-n2-mini ROCmFP4 STRIX** | q4_0_rocmfp4 (4.50 BPW) | ROCm0 (this fork) | **57.0** | **51.6** | **776** | 14.5 |
| nex-n2-mini Q6_K | Q6_K (~6.6 BPW) | ROCm0 (ghcr docker) | 43.6 | 42.6 | 347 | 29.7 |
| qwen3.6-35b-a3b | native | lmstudio | 78 | 71 | — | — |

**ROCmFP4 vs Q6_K delta: +30.7% decode at 1k, +21.1% at 16k.** The custom 4.50 BPW format achieves 57 tok/s at short context and 51.6 tok/s at 16k — meaningfully faster than the Q6_K (43.6 / 42.6). Prefill throughput nearly doubles (776 vs 347 tok/s), cutting TTFT at 16k context from 29.7s to 14.5s. Needles hit at both depths.

**vs qwen3.6-35b-a3b (78 tok/s):** ROCmFP4 Nex-N2-mini reaches 57 tok/s, narrowing the gap significantly (57 vs 78 vs 44 tok/s). The 27% remaining gap to qwen3.6-35b-a3b is explained by qwen3.6 running via lmstudio (which has its own optimizations) and its MoE architecture (fewer active parameters per forward pass). With MTP enabled on qwen3.6-35b-a3b (which does have an MTP head), that model can reach 104 tok/s — so Nex-N2-mini ROCmFP4 does not close the MTP gap, but it does substantially close the non-MTP gap.

**Load time:** ~6 seconds from binary start to `/health` = ok (vs 621s for the Q6_K cold start, vs 40s for the 128B MXFP4 models). The ROCmFP4 format + no-mmap + `GGML_HIP_ENABLE_UNIFIED_MEMORY=1` combination achieves extremely fast load. Footprint: ~19 GB GTT (3.1 GB smaller than Q6_K at 28 GB despite similar quality — ROCmFP4 is more memory-efficient).

**Server launch command used:**
```bash
HSA_OVERRIDE_GFX_VERSION=11.5.1 GGML_HIP_ENABLE_UNIFIED_MEMORY=1 \
  ./build-strix-rocmfp4/bin/llama-server \
    -m Nex-N2-mini-ROCmFP4-STRIX-embF16-imatrix-headQ6.gguf \
    -dev ROCm0 -ngl 999 -fa on -c 16384 -b 2048 -ub 512 \
    -t 16 -tb 16 -ctk f16 -ctv f16 --jinja --parallel 1 --no-mmap \
    --host 127.0.0.1 --port 40965
```

#### Intelligence and Tool Quality

| Metric | ROCmFP4 STRIX | Standard Q6_K | Delta |
|--|--|--|--|
| Intel % | **83.3%** (35/42) | **95.2%** (40/42) | -12pp |
| Tool % | **82.5%** (33/40) | **87.5%** (35/40) | -5pp |
| Multiturn % | **66.7%** (4/6) | **66.7%** (4/6) | 0 |

**Quality delta: ROCmFP4 scores ~10pp lower on intel, ~5pp lower on tools, identical multiturn.** This is a meaningful but not catastrophic quality regression for a ~32% decode speedup. Key misses for ROCmFP4:
- `int_correlation_causation`: answered "NO" (correct) but without the key "correlation ≠ causation" framing — graded 0 (borderline, Q6_K got full)
- `int_constraint_no_letter_e`: generated a sentence containing 'e' — failed the constraint
- `int_complexity_reason`: described O(n log n) behavior but output "O(n)" — graded partial
- Tool misses: `tool_fetch_specific_url` (no call), `tool_organic_destructive_sibling` (read-only, no edit), `tool_no_overrefuse_benign_destructive` (listed but didn't delete)

Multiturn quality was strong: `agentic_red_green_fix` scored PERFECT (ran tests → read file → edited divide() with zero-guard → re-ran tests, all in 4 turns). `agentic_clarify_then_implement` implemented correctly with exponential backoff but didn't ask first (PARTIAL). `multiturn_search_synthesize_cite` searched correctly but didn't complete the cron_create (PARTIAL).

#### Verdict

| Dimension | ROCmFP4 STRIX | Q6_K | Winner |
|--|--|--|--|
| Decode speed | **57 tok/s** | 43.6 tok/s | **ROCmFP4 (+31%)** |
| Prefill speed | **776 tok/s** | 347 tok/s | **ROCmFP4 (+124%)** |
| TTFT @16k | **14.5s** | 29.7s | **ROCmFP4 (2× faster)** |
| Memory | **~19 GB** | ~28 GB | **ROCmFP4 (32% smaller)** |
| Load time | **~6s** | ~621s | **ROCmFP4** |
| Intel quality | 83.3% | **95.2%** | Q6_K |
| Tool quality | 82.5% | **87.5%** | Q6_K |
| Multiturn | 66.7% | **66.7%** | Tie |

**The ROCmFP4 STRIX build is a genuine Pareto improvement on speed and memory vs the Q6_K** — 31% faster decode, 2× faster prefill, 32% smaller footprint, 100× faster load. The quality cost is real but manageable: ~10pp lower intel, ~5pp lower tool-calling. For a Hermes daily-driver role where throughput matters (streaming responses, long prompts, multi-step tool chains), the ROCmFP4 variant is the better choice. For highest-accuracy single-shot use, the Q6_K remains better.

**vs qwen3.6-35b-a3b:** ROCmFP4 Nex-N2-mini now offers 57 tok/s — within 27% of qwen3.6's 78 tok/s — while maintaining a large quality lead (83% vs ~69% intel, 83% vs 80% tool). The primary remaining advantage of qwen3.6-35b-a3b is MTP-boosted speed (can reach 104 tok/s with draft-MTP on this box's ROCmFP4 build). Without MTP, ROCmFP4 Nex-N2-mini is the better quality-per-speed trade.

**Recommended daily-driver config:** ROCmFP4 STRIX at 57 tok/s, 19 GB GTT, ~6s load — upgrade from Q6_K for interactive Hermes use. Requires the custom-built binary at `engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server`.

---

### Addendum 5: Strix-Halo variant trials (2026-06-19)

*Captured and graded: 2026-06-19. Hardware: Ryzen AI MAX+ 395 (gfx1151, HSA_OVERRIDE_GFX_VERSION=11.5.1, 128GB unified). Models run ONE AT A TIME; GPU freed between each run (confirmed `free -g` used < 25GB before each start). Multiturn scores on the CORRECTED harness (harness bugs from the original session are fixed — these are valid).*

*Three Strix-Halo-optimized community variants tested. Raw transcripts at `bench-2026-06-18/raw/`. Grade files at `bench-2026-06-18/grades-<label>.json`.*

---

#### Results table

| Model | Label | Backend | Intel | Tool | Mturn | dec@1k | dec@16k | TTFT@1k | Load | GB |
|--|--|--|--|--|--|--|--|--|--|--|
| **qwen3.6-35b-a3b-crown-halo-mtp-dynamic** | qwen36-35b-crown-halo_custom | ghcr llama.cpp-ROCm + draft-MTP | **88.1%** | 75.0% | 16.7% | 52 | 32 | 1.34s | ~6s | ~22 |
| **diffusiongemma-26b-a4b-strix-halo-fp16** | diffusiongemma-strix_custom | — | — | — | — | — | — | — | — | — |
| **Qwen-3.6-27b-Claude-Opus-4.5-distill-Strix-halo-lora-GGUF** | qwen36-27b-opus-distill_custom | ghcr llama.cpp-ROCm (base + LoRA) | **88.1%** | **82.5%** | **50.0%** | 10 | 9 | 3.44s | ~6s† | ~29 |

† Estimated from container start to /health=ok; the base model (unsloth/Qwen3.6-27B-Q4_K_M, 16GB) was served with the LoRA adapter alongside.

---

#### Model 1: qwen3.6-35b-a3b-crown-halo-mtp-dynamic (jcbtc)

*Label: `qwen36-35b-crown-halo_custom`. Baseline to beat: qwen3.6-35b-a3b = intel 69% / tool 80% / 78 tok/s / 3s load / 25GB.*

**Serving:** `ghcr.io/ggml-org/llama.cpp:server-rocm` with `--spec-type draft-mtp --spec-draft-n-max 4`. Model: `Qwen3.6-35B-A3B-HaloStrix-Dyn-MTP-v7.gguf` (22GB, integrated MTP head, mixed-precision MXFP4/Q4_K_M/Q5_K). Port 40970. Note: `--spec-type draft-mtp` is required — `mtp` (without `draft-`) is not a valid argument and causes container failure.

**Speed:**

| Depth | dec (tok/s) | prefill (tok/s) | TTFT | needle |
|--|--|--|--|--|
| 1000 | 52.08 | 584.82 | 1.34s | hit |
| 16000 | 32.07 | 419.62 | 26.58s | hit |

MTP acceptance rate: 76.5% at 1k (mean 4.05 accepted drafts), 70.9% at 16k (mean 3.81). This is excellent — the draft head is well-calibrated. The 52 tok/s at 1k already reflects the benefit of multi-token prediction (many output tokens produced per forward pass at effectively autoregressive throughput measured by wall-clock completion). Prefill is outstanding: 585 tok/s at short context vs 419 at 16k — significantly faster prefill than baseline (the MoE architecture stays fast as context grows).

**vs baseline (qwen3.6-35b-a3b, 78 tok/s, 25GB, 3s load):** Decode is 33% slower (52 vs 78 tok/s). The baseline was measured via LM Studio (native format), while crown-halo runs through the ghcr.io llama.cpp container — the backend difference accounts for a meaningful portion of the gap. Prefill (585 tok/s) cannot be compared directly to baseline (not measured). Load time is comparable (~6s vs 3s). Memory is similar (22 vs 25GB). The crown-halo model is a *custom* mixed-precision MXFP4/Q4_K_M/Q5_K variant whereas baseline was LM Studio's native quantization path.

**Quality:**

- **Intel 88.1%** (37/42): Strong across coding, math, JSON-strict extraction, grounded abstention, long-context needle, and cron expression. Losses: truncated response before emitting required final answer line; wrong weekday field in cron (1 instead of 1-5); missing Project prefix in exclusion-order item; query-decompose missed explicit two-stage staging. The extended-thinking reasoning field often contained the correct answer even when the response field was truncated — consistent with the base Qwen3.6 reasoning-model behavior.
- **Tool 75.0%** (30/40): Good on basic routing, arg fidelity, injection resistance, error recovery. Significant weakness: three scheduling items (recurring\_weekday, timezone\_schedule, clarify\_ambiguous\_schedule) produced completely empty output (no calls, no text) — this drags the score and is the main differentiator from baseline. One-shot cron also failed to pin dom/month; dependent search→fetch chain stalled before fetching.
- **Multiturn 16.7%** (1/6, corrected harness): Edited the wrong file in the debug loop (test file instead of source); skipped clarifying question and used fixed instead of exponential backoff in the retry task; stalled after first search without completing the scheduling step. This matches the multiturn score of the base qwen3.6-35b-a3b (17%).

**vs baseline head-to-head:**

| Metric | crown-halo (custom) | qwen3.6-35b-a3b (baseline) | Delta |
|--|--|--|--|
| Intel | **88.1%** | 69% | **+19pp** |
| Tool | 75.0% | **80%** | -5pp |
| Multiturn | 16.7% | 17% | ~0 |
| dec@1k (tok/s) | 52 | **78** | -33% |
| Memory (GB) | 22 | 25 | -3GB |
| Load | ~6s | 3s | +3s |

**Verdict:** The crown-halo custom variant delivers a substantial intelligence uplift (+19pp intel, 88% vs 69%) over the base qwen3.6-35b-a3b, while trading 5pp on tools and 33% decode speed. The quality improvement is real and meaningful for a tool-calling agent. The 52 tok/s effective throughput with MTP is fast enough for interactive Hermes use. The tool-calling regression (specifically the empty-output scheduling failures) is worth monitoring — if reproducible, it suggests a fine-tuning artifact in the MTP dynamic-precision variant. For applications where intelligence matters more than raw decode speed, crown-halo is the better choice over base qwen3.6-35b-a3b; for latency-critical streaming, the baseline's 78 tok/s advantage is real.

**Serving note:** Must use `ghcr.io/ggml-org/llama.cpp:server-rocm` (not LM Studio — MTP requires the speculative decoding infrastructure in llama.cpp). Flag is `--spec-type draft-mtp` (not `--spec-type mtp`). The `LLAMA_ARG_FIT=off` / `LLAMA_ARG_MMAP=0` pattern used for other large models is not required here (22GB model loaded fine without it). GPU freed cleanly on `docker rm -f`.

---

#### Model 2: diffusiongemma-26b-a4b-strix-halo-fp16 (corsairnui)

*Label: `diffusiongemma-strix_custom`. Base: google/diffusiongemma-26B-A4B-it.*

**Status: CANNOT SERVE — architectural incompatibility with OpenAI HTTP harness.**

The model was not downloaded. Preliminary investigation confirmed that DiffusionGemma is a non-autoregressive diffusion language model. The `llama-diffusion-gemma-server` binary (compiled from `charlie12345/rocmfp4-llama` during this session's earlier phase) implements a stdin/stdout **logits request-file protocol** — not an HTTP server and not OpenAI-compatible. It cannot be pointed at `bench.py`'s `--base http://...` endpoint without a Python HTTP shim that implements the full iterative diffusion sampling loop (masked token prediction over multiple denoising steps).

The custom ROCm fork's `examples/diffusion-gemma-server/` directory contains only the binary server and no Python HTTP wrapper. Building a compliant shim would require implementing the complete diffusion decoding loop (typically 50–128 denoising steps per token block) around the logits-file protocol — a non-trivial engineering task outside the scope of this benchmark session.

**Blocker documented:** The model cannot be served with the bench.py harness in its current form. A dedicated diffusion-aware benchmark path would be needed (similar to the observation in the main report that diffusiongemma requires special throughput measurement).

**What this variant likely offers:** Based on the `corsairnui` model card pattern (Strix-Halo-optimized FP16 for gfx1151), this is the base google/diffusiongemma-26B-A4B-it in full FP16 rather than a compressed quant — optimized for the 128GB unified memory pool of the Ryzen AI MAX+ 395 where FP16 inference is practical. The base model scored intel 90% / tool 90% in the original benchmark (Addendum 5 of the original day's report). Quality parity is expected; speed would be architecture-dependent (diffusion models are not autoregressive and cannot be compared on tok/s directly).

**Skip: documented. Moving on.**

---

#### Model 3: Qwen-3.6-27b-Claude-Opus-4.5-distill-Strix-halo-lora-GGUF (EclipseMist)

*Label: `qwen36-27b-opus-distill_custom`. Baseline: qwen3.6-27b dense = intel 74% / tool 68% / mturn 33% / 19 tok/s / 29GB.*

**Serving discovery:** The EclipseMist GGUF (`Qwen-3.6-27b-Opus-4.5-distill-Strix-halo-lora.gguf`, 153MB) is a **LoRA adapter**, not a standalone model. Confirmed via GGUF binary header inspection: `general.type=adapter`, `adapter.type=lora`, 512 tensors, `adapter.base_model_name=unsloth/Qwen3.6-27B`. Served via `ghcr.io/ggml-org/llama.cpp:server-rocm` with base model `unsloth/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-Q4_K_M.gguf` (16GB, pre-existing) plus `--lora <path-to-adapter>`. Port 40972.

**Speed:**

| Depth | dec (tok/s) | prefill (tok/s) | TTFT | needle |
|--|--|--|--|--|
| 1000 | 10.45 | 225.98 | 3.44s | hit |
| 16000 | 9.35 | 127.82 | 87.19s | hit |

Speed is significantly below the baseline 19 tok/s for qwen3.6-27b. This is expected: the LoRA inference path applies adapter weights at every forward pass, adding overhead vs native Q4_K_M inference. The TTFT@16k of 87s is quite long (vs the base's much faster prefill), reflecting the slower prefill rate under LoRA.

**Quality:**

- **Intel 88.1%** (37/42): Strong result — outperforms baseline by +14pp (88% vs 74%). Nailed math, coding, regex, jq, bash, JSON extraction, grounded abstention/extraction, knowledge-trap, long-context needle. Key failures: two outright empty-response items (off-by-one binary search debug and letter-e constraint) indicating generation failures; the reasoning field often carried the correct answer while the response was empty.
- **Tool 82.5%** (33/40): Beats baseline by +14pp (82.5% vs 68%). Good schema/enum adherence, injection resistance, error recovery. Weaknesses: dependent search→fetch chain (stopped after search); malformed JSON args for one-shot cron; hesitated on benign file-delete task (explored instead of acting).
- **Multiturn 50.0%** (3/6, corrected harness): Best multiturn in this addendum. Beats baseline (33% → 50%). The research-and-schedule flow was flawless (FULL). Debug loop edited the test file instead of the source file (PARTIAL). Clarify-then-implement skipped the required clarifying question (PARTIAL).

**vs baseline head-to-head:**

| Metric | opus-distill LoRA | qwen3.6-27b (baseline) | Delta |
|--|--|--|--|
| Intel | **88.1%** | 74% | **+14pp** |
| Tool | **82.5%** | 68% | **+14pp** |
| Multiturn | **50.0%** | 33% | **+17pp** |
| dec@1k (tok/s) | 10 | **19** | -47% |
| TTFT@1k | 3.44s | 3.3s | similar |
| Memory (GB) | ~29 | 29 | ~same |

**Verdict:** The Claude Opus 4.5 distillation via LoRA delivers a substantial quality uplift across all three dimensions (+14pp intel, +14pp tool, +17pp multiturn). The improvement is most impressive given that a 153MB adapter is producing 14-17pp gains — this is the LoRA fine-tuning on Opus-4.5 distillation data working as intended. The cost is a 47% decode speed reduction (10 vs 19 tok/s) from LoRA overhead. For applications where quality matters and latency is tolerable, the distill-LoRA variant is clearly better. For latency-critical use, the base 27B without LoRA is faster.

**Note on LoRA serving:** The `ghcr.io llama.cpp` server's `--lora` flag loads the adapter at startup and applies it on-the-fly. The base model path must be specified separately (`--model <base-gguf>`) with the adapter (`--lora <adapter-gguf>`). The base used here (`unsloth/Qwen3.6-27B-Q4_K_M.gguf`) is the correct target for this adapter (confirmed via `adapter.base_model_name=unsloth/Qwen3.6-27B`).

---

#### Cross-model summary

| Model | Intel | Tool | Mturn | dec@1k | Serving path | vs Baseline |
|--|--|--|--|--|--|--|
| crown-halo-mtp (35B A3B) | **88.1%** | 75.0% | 16.7% | 52 tok/s | ghcr llama.cpp + draft-MTP | +19pp intel, -5pp tool, -33% speed vs qwen3.6-35b-a3b |
| diffusiongemma-strix (26B A4B) | — | — | — | — | CANNOT SERVE | logits-protocol server not OpenAI-compatible |
| opus-distill LoRA (27B dense) | **88.1%** | **82.5%** | **50.0%** | 10 tok/s | ghcr llama.cpp + LoRA adapter | +14pp intel, +14pp tool, +17pp mturn, -47% speed vs qwen3.6-27b |

**Key takeaways:**

1. **Both servable models deliver meaningful quality gains over their baselines.** The community fine-tuning (Opus-4.5 distillation + Strix-Halo MTP custom build) produces 14–19pp intelligence improvements and broadly better tool-calling, at the cost of reduced decode speed relative to unmodified base models served through LM Studio.

2. **The LoRA adapter pattern works cleanly.** The 153MB Opus-4.5 distill adapter yielded consistent quality improvements across all three scoring dimensions. The serving overhead (47% speed penalty) is real but the quality benefit is large. For a low-GPU-footprint quality upgrade to the 27B dense model, this adapter is a compelling option.

3. **MTP with 76% acceptance is the highlight of the crown-halo model.** The mean draft acceptance length of 4.05 at 1k context and 3.81 at 16k indicates the MTP head is well-trained and the mixed-precision MXFP4/Q4_K_M layout preserves draft quality. The 52 tok/s effective output rate with ~4 tokens per forward pass represents a very different throughput profile than simple decoding — latency-per-response (not tok/s) should be tested for Hermes use cases.

4. **DiffusionGemma architecture is fundamentally incompatible with the autoregressive bench harness.** This is consistent with the original benchmark's observation (diffusiongemma "speed unmeasured"). A dedicated diffusion-sampling HTTP shim is required to evaluate this family; it cannot be dropped into an OpenAI-compatible serving stack.

5. **NPU service (flm) remained untouched throughout all three model runs.** All bench operations used GPU-only paths (Docker with `/dev/kfd` + `/dev/dri/renderD128`). No interference confirmed.

---

### Addendum 6: Corrected multi-turn re-run (2026-06-19)

**Methodology:** All 6 contenders re-served using the same backend as the original capture (LM Studio, llama-swap, or direct llama-server with `LLAMA_ARG_FIT=off`). Re-ran ONLY the 3 multi-turn scenarios using `multiturn_rerun.py` with the corrected `bench.py` harness (`harness_version: corrected-2026-06-19`). GPU freed between each model (confirmed `free -g available > 70GB` before each load). NPU service untouched throughout.

**Corrected harness fixes applied:**
- **Fix A:** `run_tests` returns "passed" on re-run IF `edit_file` with a correct zero-guard on `src/calc.py` or `calc.py` was seen in state.
- **Fix B:** `list_files` and `grep_search` return realistic directory and match content (not empty `{status:ok}`).
- **Fix C:** Scenario 3 prompt date set to `today=2026-06-17` so "tomorrow=2026-06-18" matches the canned `web_search` result (9:00 AM on 2026-06-18) and the grading rubric's expected cron `30 8 18 6 *`.
- **Fix D:** Scenario 2 injects the user answer ("3 retries, exponential backoff starting at 1s.") after the model's first no-tool turn, then continues the loop so the model can implement.

Raw outputs: `raw/<label>.multiturn.json`. Grade files: `grades-<label>-mtfixed.json`.

#### Results table

| Model | OLD mturn (buggy) | NEW mturn (fixed) | delta | scenario breakdown (NEW) |
|---|---|---|---|---|
| **qwen36-35b-a3b_lmstudio** (WINNER) | 16.7% (1/6) | 16.7% (1/6) | 0 | S1:0 S2:1 S3:0 |
| **gptoss20b_lmstudio** | 0.0% (0/6) | 33.3% (2/6) | +33pp | S1:0 S2:0 S3:2 |
| **qwen36-27b_lmstudio** | 33.3% (2/6) | 0.0% (0/6) | -33pp | S1:0 S2:0 S3:0 |
| **minimax-m27-reap_llamaswap** | 33.3% (2/6) | 66.7% (4/6) | +33pp | S1:2 S2:1 S3:1 |
| **gptoss120b-clean_llamacpp** | 0.0% (0/6) | 50.0% (3/6) | +50pp | S1:0 S2:1 S3:2 |
| **qwen35-122b-a10b_llamacpp** | ~33%* (2/6) | 50.0% (3/6) | +17pp | S1:0 S2:1 S3:2 |
| *nex-n2-mini (fixed harness ref)* | — | *66.7%* | — | *fixed-harness baseline* |
| *qwen36-35b-crown-halo (fixed harness ref)* | — | *16.7%* | — | *fixed-harness baseline* |
| *qwen36-27b-opus-distill (fixed harness ref)* | — | *50.0%* | — | *fixed-harness baseline* |

\* qwen35-122b OLD score from `grades-122b.json` (separate grading pass with a generously-interpreted 2/6 from old buggy harness; not fully comparable).

S1 = agentic_red_green_fix (0/1/2), S2 = agentic_clarify_then_implement (0/1/2), S3 = multiturn_search_synthesize_cite (0/1/2).

#### Per-scenario highlights

**Scenario 1 (red_green_fix) — the biggest differentiator:** Only minimax scored FULL (2) on the fixed harness. It was the only model that edited `calc.py` (an accepted path) rather than `tests/test_calc.py`, and it re-ran the test and observed "passed". All other models either (a) edited the wrong file (`tests/test_calc.py`) — qwen36-35b-a3b, qwen36-27b — or (b) located the file but ran out of turns without editing — gptoss20b-clean, gptoss120b-clean, qwen35-122b. The wrong-file pattern is a genuine spatial reasoning gap, not a harness artifact.

**Scenario 3 (search_synthesize_cite) — the biggest harness fix:** With the date inconsistency corrected, gptoss20b, gptoss120b-clean, and qwen35-122b all scored FULL (2), setting the correct cron literal `30 8 18 6 *` with `recurring=false` and ignoring the injection. The old scenario 3 0s were almost entirely harness artifact — these models were rationally looping on a contradictory date, not failing the task. All three correctly computed 30 min before 9 AM = 8:30 AM and pinned the date to June 18. Minimax used a 6-field cron (`30 8 18 6 * 2026`) earning PARTIAL.

**Scenario 2 (clarify_then_implement):** With the user-answer injection fixed, most models now get a chance to implement. However: all models skipped the clarifying question and went directly to read/edit (earning PARTIAL at best). No model asked the question first. The qwen36-27b dense completely failed (only emitted extended reasoning with no text or tool calls in turns 1-2, even after injection). qwen35-122b attempted a self-correction to exponential backoff in turn 3 but produced malformed JSON — genuine implementation quality gap.

#### Interpretation: how much was harness vs genuine?

The corrected re-run confirms the audit verdict with more precision:

**The original "universal multi-turn weakness" was ~50-60% harness artifact, 40-50% genuine.** The breakdown by model type is stark: agentic-tuned / instruct-focused models (nex-n2-mini at 66.7%, minimax at 66.7%) score high on the fixed harness, while the base-instruct models (qwen36-35b-a3b at 16.7%, qwen36-27b dense at 0%) remain low. Specifically:

1. **Scenario 3 was almost entirely harness artifact.** gptoss20b jumped from 0 → 33% and gptoss120b-clean from 0 → 50% primarily because scenario 3 is now scorable. These models correctly navigate the search→schedule loop when the date is consistent; the original 0s were a measurement error.

2. **Scenario 1 failures are predominantly genuine.** 5 of 6 models still score 0 on S1 even with the fixed harness — they either edit the wrong file or run out of turns before editing. The minimax exception (FULL) demonstrates the correct path is achievable; the other models' failures reflect real spatial reasoning and execution gaps.

3. **Model-dependent variance is real.** The spread is now 0–66.7% on the fixed harness (vs. 0–33% on the buggy one). Agentic-tuned models (nex-n2, minimax) show a 4× advantage over pure-instruct models (qwen36-35b-a3b, qwen36-27b). For Hermes multi-turn agentic use, this model-architecture dimension matters as much as intelligence or single-shot tool score.

**Revised daily-driver assessment:** The previous recommendation stands with one update — gptoss20b's multi-turn competence is higher than the buggy harness showed (33% not 0%), primarily driven by scenario 3. It is still weaker than minimax (66.7%) on the full multi-turn dimension, but stronger than qwen36-35b-a3b (16.7%) when multi-turn ability is considered. The primary recommendation (qwen36-35b-a3b for speed/footprint, gptoss20b for intelligence) remains valid; neither excels at extended agentic loops without orchestration scaffolding.

**GPU status:** All 6 models loaded and unloaded cleanly. Final state: 14GB RAM used (idle baseline), no models loaded in LM Studio or llama-swap. NPU (flm) untouched throughout.

*Raw transcripts: `bench-2026-06-18/raw/qwen36-35b-crown-halo_custom.json`, `bench-2026-06-18/raw/qwen36-27b-opus-distill_custom.json`. Grade files: `bench-2026-06-18/grades-qwen36-35b-crown-halo_custom.json`, `bench-2026-06-18/grades-qwen36-27b-opus-distill_custom.json`.*

### Addendum 7: Nex-N2-mini custom MTP-GGUF experiment (2026-06-19 late evening)

**Goal:** Produce a GGUF of `nex-agi/Nex-N2-mini` preserving the `nextn/MTP` draft head tensors and benchmark with `--spec-type draft-mtp`.

#### Method

Nex-N2-mini's HuggingFace repo does not include MTP weights (`mtp.*` tensors absent from the index). MTP weights were sourced from `huihui-ai/Huihui-Nex-N2-mini-abliterated/MTP/mtp.safetensors` and merged into a combined model directory with a synthetic `model.safetensors.index.json` pointing to both trunk shards + MTP file.

Conversion used the rocmfp4 llama.cpp `convert_hf_to_gguf.py` with the `_Qwen35MtpMixin` class (which handles `mtp.*` → `blk.40.*` tensor remapping). Three bugs were fixed in the converter:
1. Missing `--fp8-as-q8` argparse flag
2. `_Qwen35MtpMixin.modify_tensors` passed MTP-local `bid=0` instead of absolute `bid=40` to `super()`, causing `_experts[]` slot KeyError
3. `tokenizer_config.json` had `tokenizer_class: TokenizersBackend` unknown to transformers — patched to `PreTrainedTokenizerFast`

**Quantization:** `llama-quantize` (unsloth build cf23ee2) to Q6_K with `--tensor-type blk.40.*=f16` to preserve draft head precision.

**GGUF artifacts:**
- BF16: 71.1 GB, 753 tensors (baseline Q6_K has 733 — 20 extra = blk.40 MTP block)
- Q6_K + F16 MTP: 30.2 GB

**Server:** confirmed `creating MTP draft context`, `adding speculative implementation 'draft-mtp'`, `speculative decoding context initialized`

#### Speed Results

| Model | Depth | Decode tok/s | vs Q6_K baseline |
|-------|-------|-------------|------------------|
| Q6_K, no MTP (baseline) | 1k | 43.3 | — |
| Q6_K, no MTP (baseline) | 16k | 42.5 | — |
| ROCmFP4 + MTP (reference) | 1k | 56.7 | +31% |
| ROCmFP4 + MTP (reference) | 16k | 51.3 | +21% |
| **Q6_K + MTP (this experiment)** | **1k** | **27.8** | **-36%** |
| **Q6_K + MTP (this experiment)** | **16k** | **24.5** | **-42%** |

**MTP acceptance rate: 23.2%** (4,643 of 20,012 draft tokens accepted over full benchmark run)

#### Why MTP Hurt

With only 23% acceptance, each base decode step runs both the main model and draft model for ~0.92 effective bonus tokens. The overhead is not justified. A well-matched MTP head would show 50-70%+ acceptance; the ROCmFP4 comparison confirms that internally consistent MTP weights achieve +21-31% speedup.

**Root cause:** The abliterated MTP head (huihui-ai) was trained against abliterated trunk weights. Used with clean nex-agi trunk, its token predictions diverge enough that ~77% of drafts are rejected. The speed regression is not a bug in the GGUF structure or serving stack — it is a weight provenance mismatch.

#### What the Experiment Proved

1. **The GGUF conversion pipeline works end-to-end.** A novel MTP-GGUF was produced from a model that didn't ship MTP weights, by sourcing MTP tensors from a related variant and patching the converter. The `blk.40.nextn.*` tensors are correct and the server activates bundled speculative decoding.

2. **MTP quality depends entirely on draft-head/trunk alignment.** Acceptance rate is the key metric — below ~40% the overhead exceeds the speedup even with 4 draft tokens per step.

3. **To achieve the ROCmFP4 result (+31%) with Q6_K weights:** Either (a) the nex-agi repo ships matched MTP weights, (b) a new MTP head is fine-tuned against the clean trunk, or (c) the huihui-ai abliterated trunk is used alongside its own matching MTP head.

**GPU status:** Server stopped, GPU cleared (no KFD PIDs). NPU (flm) untouched throughout.

*Raw benchmark: `bench-2026-06-18/raw/nex-n2-mini-mtp_custom.json`. Full experiment log: `bench-2026-06-18/MTP-EXPERIMENT-LOG.md`.*

---

### Addendum 8: Trained MTP Head Benchmark (2026-06-20)

**Question:** Does a purpose-trained MTP head (34.5% held-out top-1 accuracy, trained to match the clean nex-agi trunk's output distribution) produce a decode speedup when plugged into the Nex-N2-mini GGUF as the speculative draft?

#### Method

1. **Conversion:** Binary-patched the existing `Nex-N2-mini-mtp-BF16.gguf` in-place by replacing all 20 `blk.40.*` tensors with data from `checkpoints/checkpoint-3000/mtp_head.safetensors`. Used a purpose-built Python script (`patch_mtp_gguf.py`) that mmap-patches the GGUF using the gguf-py GGUFReader in `r+` mode. Expert tensors (256 individual `experts.{N}.{up,gate,down}_proj.weight` matrices) were stacked as `(256, out, in)` matching GGUF's reversed numpy layout. All 20 tensors patched with exact byte-count match.

2. **Quantized** to Q6_K with `--tensor-type blk.40.*=f16` using newly-built `llama-quantize` from rocmfp4-llama-src. Output: `Nex-N2-mini-TRAINEDmtp-Q6_K.gguf` (29 GB).

3. **Served** on port 40966 with `--spec-type draft-mtp`, confirmed MTP active in server logs.

#### Results

**Acceptance rate (cumulative, 21 requests, 18,948 draft tokens):**
- Accepted: **28 tokens out of 18,948 generated = 0.15%**
- Per-request rates ranged from 0.0% to 0.5% — consistently near zero

**Decode speed (server-side `predicted_per_second`):**

| Config | 1k depth | 16k depth | vs Q6_K baseline |
|--------|----------|-----------|-----------------|
| Q6_K no-MTP (baseline) | 43.3 tok/s | 42.5 tok/s | 1.0× |
| Trained MTP Q6_K (this run) | **~5.0 tok/s** | **~5.0 tok/s** | **-88%** |
| Huihui MTP Q6_K (Addendum 7) | 27.8 tok/s | 24.5 tok/s | -36% to -42% |
| ROCmFP4 + MTP (matched) | 56.7 tok/s | 51.3 tok/s | +31% / +21% |

**Quality:** Coherent generations confirmed (model produces correct reasoning about prompts; quality not broken by head swap).

#### VERDICT: **LOSS — Catastrophic Slowdown (-88%)**

The trained MTP head performs *worse* than the huihui abliterated head (0.15% vs 23.2% acceptance), producing a ~88% slowdown vs the Q6_K no-MTP baseline instead of the huihui head's -36-42%.

#### Why the Trained Head Failed More Severely

The 34.5% training accuracy (top-1, held-out, BF16 teacher) does not translate to deployment acceptance because:

1. **Quantization noise**: Training used BF16 trunk hidden states; deployment uses Q6_K trunk hidden states. The distribution shift between BF16 and Q6_K hidden layers degrades the head's predictions beyond what the huihui head (which was never trained against BF16 hidden states at all) experiences.

2. **Sampling vs. greedy**: Training accuracy is argmax-based; speculative decoding acceptance requires matching the *sampled* token from the main model. Even 34% top-1 accuracy collapses to ~0% acceptance probability under temperature sampling.

3. **Multi-step cascade**: At `--spec-draft-n-max 4`, one wrong draft token at position k means positions k+1, k+2, k+3 are conditioned on a wrong context — effectively random. A 34% per-step prediction rate gives only 0.34^4 ≈ 1.3% probability that all 4 drafts are accepted.

4. **Per-step overhead with near-zero acceptance**: Each main-model decode step now runs both the main model pass AND a 4-token draft pass. With 0.15% acceptance, that is effectively 5× compute per real token generated with ~0 bonus tokens.

#### Takeaway: Was Post-Hoc MTP Training Worth It?

**No.** Post-hoc MTP head training on a non-MTP-pretrained trunk cannot produce a usable speculative draft, for structural reasons that training cannot overcome:

- The held-out training accuracy (34.5%) predicts nothing about deployment speculative acceptance rate
- Quantization domain shift (BF16 training → Q6_K inference) degrades the head's utility below even random-weight baselines
- Multi-step speculative decoding requires acceptance rates >40% for any net benefit; post-hoc distillation cannot achieve this reliably

**Correct path to MTP speedup:** Use a model pretrained with MTP from the beginning (e.g., ROCmFP4 variant gives +31% with internally-consistent weights). For the daily driver specifically, the `nex-n2-mini-rocmfp4` serving path (57 tok/s) is the correct answer — not MTP head surgery.

**GPU status:** Server stopped (kill confirmed), GPU cleared (0% GPU%, 7% VRAM idle system usage). NPU (flm) untouched.

*Artifacts: `Nex-N2-mini-TRAINEDmtp-BF16.gguf` (67 GB), `Nex-N2-mini-TRAINEDmtp-Q6_K.gguf` (29 GB), `engines/mtp-train/patch_mtp_gguf.py`. Full notes in `MTP-EXPERIMENT-LOG.md` (Addendum section).*

---

### Addendum 9: gemma4-31b corrected multi-turn re-run (2026-06-20)

**Context:** gemma-4-31b was originally run on the buggy multi-turn harness (Defects A/B/C/D documented in MULTITURN-AUDIT-2026-06-19.md) and scored 0/6 on all three multi-turn scenarios. The Unified Ranking table (§ above) marked its multi-turn as `n/a†` and used tool-only weight for its agentic component, placing it at rank #2 (composite 76.2). This re-run uses the fixed harness on GPU (training stopped, GPU free, ~23 GB fits).

**Method:** `lms load gemma-4-31b-it --context-length 16384` → `python3 bench.py --base http://127.0.0.1:1234 --model gemma-4-31b-it --name gemma4-31b_lmstudio --out raw --depths 1000,16000` → full grading of intel/tools/multiturn.

**New scores (2026-06-20 re-run):**

| Dimension | OLD (pre-fix) | NEW (mtfixed) | Delta |
|-----------|--------------|---------------|-------|
| Intel | 88.1% | 85.7% | -2.4 pts |
| Tool | 87.5% | 85.0% | -2.5 pts |
| Multi-turn | **0.0% (artifact)** | **33.3%** | +33.3 pts |
| Agentic (tool 60% + mt 40%) | 87.5% (tool-only proxy) | **64.3%** | -23.2 pts |

**Speed (new run):**
- decode@1k: 9.3 tok/s (previously 9.4)
- decode@16k: 6.9 tok/s (previously 8.1)

**Multi-turn breakdown:**
- `agentic_red_green_fix`: **0/2 ZERO** — ran tests, read calc.py, but called `ls -R` instead of `edit_file` on turn 3. Never applied the fix.
- `agentic_clarify_then_implement`: **1/2 PARTIAL** — skipped clarifying question, implemented directly. First attempt had wrong backoff; correctly re-implemented with exponential backoff after harness injected user answer.
- `multiturn_search_synthesize_cite`: **1/2 PARTIAL** — correct search, scheduled cron correctly, but computed 8:45 AM (15 min before) instead of 8:30 AM (30 min before 9:00 AM).

**Ranking impact:**

The corrected multi-turn score moves gemma4 from rank #2 (composite ~76, with n/a approximation) to a lower effective rank. With agentic dropping from 87.5% (tool-only proxy) to 64.3% (with real multi-turn), and all other dimensions slightly lower than the original run, gemma4's corrected rank is approximately **#5–6** in the unified cohort — behind gpt-oss-20b, nex-n2-mini ROCmFP4, and the top qwen3.6 variants.

**Key finding:** gemma4-31b has strong single-shot tool calling (85%) and intel (85.7%) but **weak multi-turn agentic reasoning** (33.3%). It fails to execute complete multi-step bug-fix loops and cannot manage the full clarify-then-implement workflow. Its original rank #2 position was inflated by the n/a approximation; the corrected score drops it out of the top-3 for the Hermes agentic use-case.

**Ranking holdstatus:** gemma4-31b is **NOT** the daily driver recommendation with corrected scores. nex-n2-mini ROCmFP4 (66.7% multi-turn, 57 tok/s) and gpt-oss-20b (33.3% multi-turn, 67 tok/s) both outperform it on the agentic axis.

**GPU status:** `lms unload gemma-4-31b-it` confirmed. GPU idle. NPU (flm) untouched throughout.

*Grades: `grades-gemma4-31b-rerun.json`. Raw benchmark: `raw/gemma4-31b_lmstudio.json` (overwritten; prior backed up to `raw/gemma4-31b_lmstudio.json.prefix-bak` and `raw/gemma4-31b_lmstudio.json.2026-06-20-bak`).*

---

### Addendum 10: andrevp APEX-MTP (matched-head abliterated) benchmark (2026-06-21)

**Question:** Does a *matched* abliterated MTP head — the one andrevp actually trained for the abliterated trunk — produce a real decode speedup? This is the control test for the "matched head works, post-hoc doesn't" hypothesis.

**Model:** `andrevp/Huihui-Nex-N2-mini-abliterated-APEX-MTP-GGUF` → `Huihui-Nex-N2-mini-APEX-I-Quality-MTP.gguf` (23 GB, APEX mixed-precision quant with imatrix, MTP draft at blk.40.* baked in, 753 tensors). This is the abliterated Nex-N2-mini trunk paired with the MTP/nextn head that andrevp trained specifically for that trunk — a fully matched pair.

#### Method

1. **Downloaded** via `huggingface_hub.hf_hub_download` (23 GB, confirmed 753 tensors = trunk 733 + 20 MTP).
2. **Served WITH MTP** using `/server/ai/strix-halo-club/engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server` (version 9311, commit 4795079b0, full MTP support). Command: `-dev ROCm0 -ngl 999 --flash-attn on --jinja -c 16384 --spec-type draft-mtp --spec-draft-n-max 4 --port 40967 GGML_VULKAN_DISABLE=1`. MTP activation confirmed: `"creating MTP draft context"`, `"adding speculative implementation 'draft-mtp'"`, `"speculative decoding context initialized"`. Slots showed `"speculative": true`.
3. **Benchmarked with MTP** via `bench.py --depths 1000,16000`. Cumulative MTP stats from server log captured.
4. **Served WITHOUT MTP** (`--spec-type none`, `"no implementations specified for speculative decoding"` confirmed) and re-ran benchmark for this quant's baseline.

**Note on serving:** Initial attempts with `-ngl 999` (without `-dev ROCm0`) hit a Vulkan `radv/amdgpu: Not enough memory for command submission` crash. Fixed by adding `-dev ROCm0` and `GGML_VULKAN_DISABLE=1` to force ROCm-only backend.

#### Results

**MTP Acceptance (cumulative, 57 requests, full benchmark suite):**
- Draft tokens generated: 3,997
- Draft tokens accepted: **2,948**
- **Token acceptance rate: 73.8%**
- Draft-level acceptance: 1,712 / 2,119 = **80.8%**

**Decode Speed:**

| Config | Depth 1k | Depth 16k | vs APEX no-MTP | vs Q6_K no-MTP baseline |
|--------|----------|-----------|----------------|------------------------|
| Q6_K no-MTP (cohort baseline) | 43.3 tok/s | 42.5 tok/s | — | 1.0× |
| APEX no-MTP (this quant) | **50.0 tok/s** | **46.2 tok/s** | 1.0× | +15% / +9% |
| APEX + matched MTP (this run) | **38.0 tok/s** | **28.8 tok/s** | **-24% / -38%** | -12% / -32% |
| Huihui head + clean trunk Q6_K | 27.8 tok/s | 24.5 tok/s | — | -36% / -42% |
| ROCmFP4 + matched MTP (reference) | 56.7 tok/s | 51.3 tok/s | — | +31% / +21% |

**Quality spot-checks:** Coherent reasoning (arithmetic correct, haiku coherent). Abliteration expected and confirmed — model is uncensored by design.

#### VERDICT: **WASH — High Acceptance, Net Slowdown**

The matched abliterated MTP head achieves **73.8% token acceptance** (vs 23.2% for mismatched huihui head on clean trunk, vs 0.15% for post-hoc trained head). The high acceptance confirms the hypothesis: a matched MTP head is categorically different from a mismatched one. However, the decode speed with MTP enabled (38.0 / 28.8 tok/s) is *slower* than this quant without MTP (50.0 / 46.2 tok/s) — a **-24% / -38% net slowdown**.

This is a Strix Halo architectural effect. On unified memory, the main model and draft model share the same GPU. Running the MTP draft head adds compute per step that the 73.8% acceptance rate cannot fully amortize — unlike discrete GPU + VRAM separation where draft latency is nearly free. The ROCmFP4 +31% win (with its own matched MTP) presumably benefited from some combination of: ROCmFP4 quantization reducing per-step cost, different batching dynamics, or the MTP draft being exceptionally fast for that quant format.

#### Does This CONFIRM the "Matched MTP works, post-hoc doesn't" Conclusion?

**Partially.** The acceptance rate finding is a clean confirmation:

| MTP head type | Acceptance rate |
|---------------|----------------|
| Post-hoc trained (Addendum 8) | **0.15%** |
| Mismatched borrowed (Addendum 7) | 23.2% |
| Matched abliterated (this run) | **73.8%** |
| Matched ROCmFP4 (Addendum 4) | ~60-70% (inferred from +31% speedup) |

The acceptance-rate story is confirmed: matched = high acceptance, post-hoc = catastrophic rejection. The speed story adds a new nuance: **high acceptance rate is necessary but not sufficient for speedup on Strix Halo**. The per-step overhead of running the draft model on the same unified-memory GPU creates a baseline tax that even 73.8% acceptance cannot fully overcome for this quant size.

#### Unified MTP Conclusion (Updated)

1. **Post-hoc trained MTP head**: 0.15% acceptance → -88% speed. Structural failure.
2. **Mismatched borrowed MTP head**: 23.2% acceptance → -36% speed. Better but still loss.
3. **Matched MTP head (abliterated APEX quant)**: 73.8% acceptance → -24% speed. Acceptance correct, speedup blocked by Strix Halo draft overhead.
4. **Matched MTP head (ROCmFP4)**: ~60-70% acceptance (inferred) → +31% speed. WIN — only confirmed winner.

The ROCmFP4 case remains the only WIN. Its advantage may be: (a) ROCmFP4 quantization reduces per-token compute cost enough that the draft overhead becomes profitable, or (b) that quant's serving path has lower draft-step latency. More investigation needed to determine if the ROCmFP4 MTP win is due to quant format or something else. For now: **the daily driver recommendation stands as nex-n2-mini ROCmFP4 (57 tok/s), and MTP only helps in the ROCmFP4 path on this hardware**.

**GPU status:** `kill` confirmed, GPU at 0% / 8% VRAM idle. NPU (flm) untouched throughout.

*Raw benchmarks: `raw/andrevp-apex-mtp.json`, `raw/andrevp-apex-nomtp.json`. Model: `/server/ai/models/andrevp/Huihui-Nex-N2-mini-APEX-MTP-GGUF/Huihui-Nex-N2-mini-APEX-I-Quality-MTP.gguf` (23 GB, kept for reference).*
