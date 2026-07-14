# NPU-Draft Speculative Decoding for Nex-N2-mini — Final Verdict

**Date:** 2026-06-21
**Box:** Strix Halo (gfx1151 GPU + XDNA NPU), 121 GB RAM, busy homelab
**Target model:** Nex-N2-mini-ROCmFP4 (19 GB GGUF) on GPU via rocmfp4 llama-server
**Draft model:** Qwen3.5-0.8B Q4_K_M (553 MiB) — **identical tokenizer to target** (definitive)
**Question:** Does an off-GPU (CPU, or eventually NPU) draft give Nex-N2 a net decode speedup? Is the NPU coordinator worth building?

---

## TL;DR — RECOMMENDATION

**Don't build the NPU coordinator. Not now, probably not ever for this box's usage pattern.**

The Phase-1 CPU-draft experiment is **inconclusive as run** (confounded by box load), but the broader picture is decisive against the project:

1. The headline "LOSS" verdict from Phase-1 is **not credible** — it rests on a contention-depressed 19.6 tok/s baseline that same-day, same-box, same-target evidence contradicts (real baseline ≈ 45-50 tok/s). **Discard the LOSS number.**
2. But the **honest conclusion is still "don't build,"** for a different and stronger reason: the NPU coordinator (Phase-2) requires a **C++ patch to llama.cpp server** (per-token prompt logprobs are absent from the binary), is **3-5 days of work**, and even a *free* draft only ever speeds up **decode of long outputs** — which collides head-on with your usage pattern (you don't keep models resident, so every query pays a cold-load + now a *second* model load + warmup before any speedup applies).
3. The one cheap thing that *might* help — **in-process CPU/GPU draft via the stock `--spec-draft-model` flag** (no patch, no coordinator) — should be **re-measured on an idle box** before any custom engineering. That is the only justified next step.

---

## (1) Phase-1 Verdict — Off-GPU (CPU) Draft, Reconciled With Adversarial Checks

### What was actually tested
Target Nex-N2-mini-ROCmFP4 on GPU (`-ngl 999`, flash-attn, `--jinja`, `-c 16384`); draft Qwen3.5-0.8B Q4_K_M on **CPU** (`--gpu-layers-draft 0 --threads-draft 8 --spec-type draft-simple --spec-draft-p-min 0.75`), draft-max ∈ {3,5,8}, three prompt types (short tool-call / 150-tok reasoning / 400-tok gen). This is the *in-process* llama.cpp speculative path — a stand-in for the eventual NPU draft.

### Acceptance — genuinely excellent (the one unambiguous positive)
**91–100% token acceptance**, verified not an artifact: target and draft share a **byte-identical tokenizer** (248,320 tokens, 247,587 merges, identical SHA256 `f307bf31f9c6130c`, identical special tokens). Acceptance read directly from `.timings.draft_n` / `.timings.draft_n_accepted`. Pattern:
- Short tool-call style → **100%** (highly predictable)
- Reasoning (~150 tok) → **~92%**
- Long gen (~400 tok) → **91–99%**

At ~92–100% acceptance with γ=5, the *theoretical* per-verify-step yield is ~4–5 tokens. A free draft at this acceptance should give roughly **3–5× decode speedup**. That is the prize — and it is real *if* the draft is actually free.

### Net decode speed — the experiment cannot answer this
Reported result: 8 of 9 with-draft samples at/below the 19.6 baseline (11–18 tok/s), one outlier at 43.39 tok/s (nmax=5, short tool-call, 100% accept). Phase-1 called this **LOSS, best_speedup_pct=0**.

**This verdict is not credible.** Reconciling the two adversarial reviews + my own on-box check:

- **The 19.6 baseline is a contention artifact, not a GPU-bound floor.** I confirmed on-box: `/tmp/apex-nomtp-server.log` (08:46 today, same build, same target, homelab services running) shows the identical model decoding at **43–49 tok/s** (`47.56 / 48.53 / 48.82 / 47.72 / 47.00 / 45.16 / 48.21 t/s`). `serve.sh` documents 57 tok/s. The claim that "19.6 is load-independent and GPU-bound" is directly falsified — the true baseline is **~45–50 tok/s**, ~2.5× higher than the anchor used.
- **The comparison was unpaired.** Phase-1's own journal records the baseline measured at load ~5.4 while the with-draft nmax=8 runs ran at load ~14. The 11 tok/s results at 92% acceptance are the signature of **CPU-draft starvation on a saturated box**, not an intrinsic spec-decode loss — exactly what you'd expect when the draft model competes with whisper + 2×ollama + frigate + litellm for cores.
- **Everything else checks out:** draft genuinely on CPU (`--gpu-layers-draft 0`, not secretly GPU); fair flags (baseline used the same ctx/flags); numbers measured not fabricated; teardown clean. I re-verified now: port 41000 free, RAM restored (48 G free / 74 avail), **FLM NPU untouched (still serving), :8085 healthy, no OOM.**

**Reconciled Phase-1 verdict: INCONCLUSIVE — `LOSS` rejected.** The run measured "CPU draft starves on a load-14 box," not "spec-decode loses." It traded GPU contention for CPU contention and could not isolate the draft's true cost. With a real ~50 tok/s baseline and 90–100% acceptance, the likely true outcome is **WASH-to-WIN on short/predictable tool-call replies, WASH on long reasoning** — the opposite of a clean loss, but *not* the 3–5× the acceptance ceiling allows, because the off-GPU draft cost is **not zero**.

### Where it would help (vs 57 tok/s target)
- **Short, highly-predictable outputs** (tool calls, structured JSON): highest acceptance (100%), the only flashes of speedup (the lone 43 tok/s sample). This is the sweet spot.
- **Long reasoning generation**: where it consistently lost even relative to its own depressed baseline — draft+verify overhead accumulates and acceptance dips to ~92%.

---

## (2) Is the NPU Coordinator Worth Building? + Phase-2 Scope

**No — and Phase-2 confirms it's expensive to even try.**

### Phase-2 scope: **NEEDS-PATCH** (pure HTTP is infeasible)
The cross-runtime design (NPU draft via flm + GPU target via llama.cpp + Python coordinator doing rejection sampling) hinges on **batched verification**: reading per-position logprobs for N externally-supplied draft tokens in one target forward pass. The installed binary **cannot do this over HTTP**:
- `/completion n_probs` returns logprobs **only for generated tokens** (`populate_token_probs()` runs only inside the generation loop). `n_predict:0` fills KV cache but never enters that loop → empty probs.
- `/v1/completions` echo is **explicitly rejected** ("Only no echo is supported"); OpenAI `logprobs`/`top_logprobs` map to generated-only `n_probs`. No vLLM-style `prompt_logprobs`.
- No `/perplexity`, `/score`, or `/eval` endpoint. `/reranking` returns pooled per-doc scores, not per-token logits.
- Upstream PR **17935** (echo+logprobs) is **closed/unmerged**; PR 15189 (umbrella) still open. Feature absent from master *and* build 7090.

**What already works** (lowers but doesn't eliminate effort): token-ID-array prompts, `cache_prompt:true` KV reuse, `n_predict:0` sequence eval, `return_tokens:true`. Only the per-prompt-token logprob readout is missing.

**Native `--spec-draft-model` doesn't fit the cross-runtime design** — its draft runs *in-process*, can't consume drafts from an external NPU/flm process. (It does prove the target-side batched-verify math exists internally; the patch just exposes it over HTTP.)

### Effort
- **C++ patch:** ~1–3 days (collect per-token logprobs during prompt-decode — same data `perplexity.cpp` computes — surface on `/completion` or `/v1/completions`; build/bottle locally, cherry-pick from closed PR 17935).
- **Python coordinator:** ~1–2 days.
- **No-patch HTTP fallback** (one-token-at-a-time via `n_predict:1`): sequential, defeats batching, **~zero speedup → effectively infeasible** as a real verifier.

**Total: 3–5 days of custom C++/Python to maybe match a result that the stock in-process flag can already approximate for free.** The ROI is poor.

---

## (3) Honest Note — The Cold-Load / TTFT Tension (the real dealbreaker)

This is the load-bearing argument, independent of any speed number:

- **You don't keep models resident.** Every query already pays a cold load of the 19 GB target.
- **Spec-decode adds a second model to load + warm up** (the 553 MiB draft, or NPU draft init). Phase-1 measured **TTFT worse with draft: 0.24–0.34 s vs 0.15 s baseline** — and that's *after* both models are resident. Cold, it's worse.
- **Spec-decode only accelerates *decode*, and only of *long* outputs.** Short replies finish before the per-step amortization pays back the extra load/warmup. Long reasoning is exactly where Phase-1 saw acceptance dip and net losses.
- **Net for your pattern:** add load latency + a second model's footprint + coordinator complexity, to speed up the *decode* portion of *long* generations only — while *worsening* TTFT and OOM-risk (a second model resident on a box that already OOM-killed once). On a box where you tear models down between uses, the steady-state-decode win never amortizes.

The NPU angle doesn't rescue this: it removes GPU/CPU contention for the draft, but adds NPU init latency, the cross-runtime coordinator, and the C++ patch — more moving parts to load and maintain per query.

---

## CLEAR RECOMMENDATION

**Don't build the NPU coordinator.** Reasons, in priority order:

1. **Wrong workload.** Spec-decode helps steady-state decode of long outputs; you cold-load per query and value low TTFT. The economics don't close.
2. **Expensive to even attempt.** Phase-2 is NEEDS-PATCH (3–5 days C++/Python); pure-HTTP is infeasible.
3. **Phase-1 doesn't justify it.** The "LOSS" is a load artifact (discard it), but even the optimistic reading is only WASH-to-WIN on short tool-calls — and short replies are where load+warmup overhead hurts most.

**The only justified next step (cheap, no patch):** if you want to settle the speedup question, re-run the **stock in-process `--spec-draft-model` flag on an idle box** (load < 1, expect ~50 tok/s baseline; the box is at load 1.85 right now). The draft GGUF is already downloaded and vocab-verified at:
`/server/ai/models/bartowski/Qwen_Qwen3.5-0.8B-GGUF/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf`
Target: `/server/ai/models/plunderstruck/Nex-N2-mini-ROCmFP4-GGUF/Nex-N2-mini-ROCmFP4-STRIX-embF16-imatrix-headQ6.gguf`

If that idle re-run shows a clear, reproducible decode win on long outputs *and* you change your mind about keeping models resident, *then* reconsider the NPU coordinator. Until both conditions hold, the in-process flag is the ceiling of what's worth touching — the cross-runtime NPU build is not worth the days of C++.

**Do not** touch flm / the always-on NPU service for any of this.
