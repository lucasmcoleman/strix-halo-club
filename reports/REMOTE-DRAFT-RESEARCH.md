# Remote / Cross-Process Draft-Token Speculative Decoding — Research Report

**Date:** 2026-06-21
**Box:** AMD Strix Halo (Ryzen AI Max+ 395) — gfx1151 RDNA3.5 iGPU (ROCm) + XDNA2 NPU, Linux
**Question:** Does a usable "draft model on a separate process/device (NPU), target on the GPU, doing speculative decoding *across* them" exist? Our blocker was that stock `llama-server` won't return per-prompt-token logprobs over HTTP, so we can't verify externally-supplied draft tokens.

---

## TL;DR (the honest answer)

1. **No turnkey product** ships "remote draft model in a separate process, verified by the target over HTTP" on ROCm/gfx1151. That part is greenfield.
2. **But your bet is correct**: the *verifier primitive* exists and is solid. **vLLM's `prompt_logprobs`** returns the target model's log-probability for *each token you supply*, over the OpenAI-compatible HTTP server. That is exactly the input a rejection sampler needs. With the target on vLLM, a remote-draft coordinator becomes **a Python glue script, not a C++ kernel patch.**
3. **Your original blocker is real and still unresolved in stock llama.cpp.** PR #17935 is **CLOSED without merge** (verified live — one research pass wrongly claimed it merged; it did not). The umbrella issue #15189 (echo+logprobs over `/v1/completions`) is **OPEN/unmerged**. So llama.cpp-as-verifier needs you to build an unmerged branch. vLLM-as-verifier needs no patch at all.
4. **This DOES change the "3–5 day C++ patch / not worth it" verdict.** If you serve the **TARGET on vLLM-ROCm**, the verifier is already solved — the project collapses to a few-hundred-line Python coordinator. The remaining risk is *ROCm/gfx1151 operational friction*, not algorithmic.
5. **Closest exact-HW prior art exists** (`mikealanni/strix-halo-pipeline`: flm-on-NPU draft + llama.cpp-on-iGPU target) but it deliberately does **NOT** do true rejection-sampled spec-decode — it uses a "prefill warming" trick *because logprobs weren't exposed when it was built*. Its own roadmap says "add true rejection sampling when llama.cpp adds `prompt_logprobs`." You can fork its skeleton and swap in the vLLM verify loop.

---

## Part 1 — Does usable remote/cross-process draft-token spec-decode exist?

### Best candidates, ranked by usefulness *to us*

| Candidate | What it is | Does true remote draft? | Exposes token verification? | ROCm/gfx1151 viable? | Maturity |
|---|---|---|---|---|---|
| **vLLM `prompt_logprobs`** | Verifier primitive (HTTP) | No (you supply the draft) | **Yes** | **Yes** (custom build) | Maintained, shipped |
| **vLLM on gfx1151 (TheRock)** | Target-server deployment | No | Yes (via prompt_logprobs) | **Yes** (finicky) | Maintained community build |
| **mikealanni/strix-halo-pipeline** | Exact-HW NPU-draft + GPU-target | Yes (coordinator) | **No** (prefill trick only) | **Yes** (built for this box) | Demo/PoC, MIT |
| **TensorRT-LLM `draft_tokens_external`** | True external-draft verifier API | **Yes** | **Yes** | **No — CUDA-locked** | Production (wrong HW) |
| **SGLang SPECTRE** | Remote drafter+verifier as separate servers | **Yes** | Yes | **No — CUDA-only, unmerged RFC** | Research RFC |
| **SpecEdge (KAIST)** | Edge-draft / server-verify over network | **Yes** | Yes | Algorithm-portable, **CUDA code** | Research-with-code |
| **PipeSpec** | Hierarchical pipeline coordinator | Yes | No | Unverified | Research-with-code |
| **Apple Mirror-SD** | Draft→NPU / target→GPU heterogeneous | Yes | Yes | **No code released** | Paper only |
| **llama.cpp echo+logprobs (#15189/#17935)** | Verifier primitive for llama.cpp | No | Yes (if built) | Yes (Vulkan/ROCm) | **#17935 CLOSED, #15189 OPEN** |

**URLs:**
- vLLM `prompt_logprobs`: https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html — *verified docstring: "Number of log probabilities to return per prompt token. When set to -1, return all vocab_size log probabilities."* Feature request https://github.com/vllm-project/vllm/issues/6508, merged via PR https://github.com/vllm-project/vllm/pull/7453.
- vLLM on gfx1151 toolbox (kyuz0): https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes — *verified: 370 stars, 172 commits, TheRock nightly ROCm, Fedora 43 toolbox, NO CUDA, runs 8B–120B+; AWQ-INT4/8 work; AITER attention patched to fall back to Triton. Does NOT itself mention DFlash/spec-decode.*
- vLLM + DFlash spec-decode on gfx1151: https://github.com/hec-ovi/vllm-awq4-qwen and https://github.com/darnoq99/strix-halo-qwen36-awq4-dflash — Qwen3.6-27B AWQ-INT4 + in-process DFlash drafter, ~24.8 t/s, ROCm 7.13, NO CUDA, `--enforce-eager` mandatory. **NB: DFlash is an *in-process* drafter — it does NOT accept external draft tokens.** Proves rejection-sampling spec-decode runs on this box; it is not itself remote-draft.
- mikealanni/strix-halo-pipeline: https://github.com/mikealanni/strix-halo-pipeline — *verified: MIT, ~2026-03-17, flm/Qwen3-1.7B draft on XDNA2 NPU + llama.cpp/Vulkan Qwen3-8B target on iGPU, aiohttp coordinator. README: "FLM's OpenAI API doesn't expose logprobs, and llama.cpp's prompt_logprobs support is still being built" → "implicit verification via prefill". Roadmap: "True rejection sampling when llama.cpp adds prompt_logprobs to the API."*
- TensorRT-LLM `draft_tokens_external`: https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/draft_target_model/README.md — CUDA Compute Capability ≥ 8.0, in-process Executor API (HTTP only via Triton BLS). Reference design, unusable on gfx1151.
- SGLang SPECTRE: https://github.com/sgl-project/sglang/issues/22044 (RFC, open/unmerged, CUDA-graph runners, no ROCm path).
- SpecEdge: https://github.com/kaist-ina/specedge — *verified: edge runs draft, server runs target, tokens exchanged over gRPC; ~2.22x server throughput; tested on A100 server + Intel Xeon edge; CUDA device IDs in configs.*
- PipeSpec: https://github.com/BradMcDanel/PipeSpec (ACL Findings 2025, code).
- Apple Mirror-SD: https://arxiv.org/abs/2510.13161 — *verified: "explicitly maps computation across heterogeneous accelerators (GPU and NPU)", 2.8–5.8x wall-time, +30% over EAGLE3 (14B–66B). No code released.*
- llama.cpp PR #17935: https://github.com/ggml-org/llama.cpp/pull/17935 — *verified CLOSED without merge, 2026-04-22, author ngxson, "server: support echo + logprobs + stream".*
- llama.cpp issue #15189: https://github.com/ggml-org/llama.cpp/issues/15189 — *verified OPEN/unmerged (concurrent PR awaiting review).*

### Verdict on existence

- **A true "accept externally-supplied draft tokens" first-class API exists only in TensorRT-LLM (CUDA-locked) and as an unmerged CUDA-only RFC in SGLang (SPECTRE).** Neither runs on gfx1151.
- **The *verifier sub-primitive* (score arbitrary supplied tokens) exists and is ROCm-viable in vLLM** via `prompt_logprobs`. This is the piece you actually need.
- **A ready-made cross-NPU/GPU coordinator for Strix Halo does not exist.** The closest (strix-halo-pipeline) intentionally skips real verification. So: you build the coordinator; everything below it is present.

---

## Part 2 — TEACH: how does a target verify *external* draft tokens? (the mechanisms)

Speculative decoding is "guess ahead, then check." A small/fast **drafter** proposes the next *k* tokens; the big **target** checks all *k* in **one** forward pass (instead of *k* sequential passes). Whatever the target accepts is free throughput. The entire game is: **how does the target check tokens it did not itself generate?**

### Mechanism A — `prompt_logprobs` (score-the-supplied-sequence). THE one that matters for us.

A transformer forward pass over a sequence computes, at every position *i*, a probability distribution over the next token — *for free, in parallel*, regardless of who chose the tokens. Normally a server throws away the distributions at prompt positions (you only asked for generated tokens). `prompt_logprobs` says: **don't throw them away — report, for each prompt position, the log-probability the model assigned to the token that actually sits there.**

So the verify trick is:
1. Build a prompt = `accepted_prefix + [draft_1, draft_2, …, draft_k]`.
2. POST it with `prompt_logprobs` set (N for top-N, or **-1 for full vocab**).
3. Read back, for each draft position, **the target's log-prob `log p_target(draft_i | context)`** — exactly the number a rejection sampler consumes.

This is *one* HTTP round-trip that scores *all k* draft tokens. No engine kernel change — it is a normal inference call with one extra field. **That is why the coordinator is glue, not a patch.** Confirmed live: vLLM docstring is literal ("per prompt token… -1 = all vocab_size"). Someone is already doing exactly this — vLLM issue #18908 is literally titled around "building a speculative decoding verification server" using `prompt_logprobs`.

> Subtlety — drafters never need logprobs. A drafter only needs to *emit candidate tokens*. All the probability machinery lives on the target. This is why your NPU `flm` process (which exposes no logprobs) is already the right tool for the draft side — that is not a limitation.

### Mechanism B — true `draft_tokens_external` (the purpose-built API)

TensorRT-LLM bakes this into the engine: a request carries `ExternalDraftTokensConfig(draft_tokens_list, draft_logits_list)`, and the target's sampler does modified rejection sampling *internally*, returning the accepted tokens directly. Cleaner (one call, target does the accept/reject for you), but **CUDA-only**. It is the *reference design* for what your vLLM glue reconstructs client-side. Mechanism A + your own accept/reject loop = Mechanism B, done in Python instead of CUDA C++.

### Mechanism C — separate drafter/verifier *server processes* (SPECTRE, SpecEdge)

Two processes, not two functions in one. The drafter server emits tokens (and sometimes its own probabilities `q`); the verifier server scores them; they talk over ZMQ/gRPC. This is *architecturally* your NPU↔GPU split. SPECTRE proves the design works (1.76–2.28x) but is an unmerged CUDA-only RFC; SpecEdge ships runnable code but on NVIDIA. **You are essentially building a tiny, ROCm-native SpecEdge** where the "network hop" is just localhost between the NPU `flm` server and the GPU vLLM server.

### Mechanism D — chain vs tree speculation

- **Chain** (what you want first): drafter proposes one linear sequence of *k* tokens; target verifies the chain; accept the longest valid prefix.
- **Tree** (SpecExec, Sequoia): drafter proposes a *branching tree* of candidate continuations; target verifies many branches in one batched pass; pick the best path. Higher acceptance, more complex, more compute. Overkill for v1 — start with chain.

### Mechanism E — rejection sampling vs greedy-argmax (lossless vs lossy)

Two ways to use the target logprobs you got from Mechanism A:

- **Greedy-argmax (lossy, simplest):** accept draft token *i* iff it is the target's most-likely next token at that position. With `prompt_logprobs`, "is it the argmax?" = "is its rank 0 / its logprob the max at that position?" Easy, robust to logprob noise, but only matches *greedy* target decoding — output ≠ a sampled target run.
- **Rejection sampling (lossless, the real thing):** accept token *i* with probability `min(1, p_target(i) / q_draft(i))`; on reject, resample from the residual `max(0, p_target − q_draft)`. Output is **provably identical in distribution** to sampling from the target alone — that is the whole point of "lossless" spec-decode. Requires both `p_target` (from `prompt_logprobs`) **and** `q_draft` (the draft's own probability for the token it proposed — which you control on the NPU side *if* `flm` exposes it; if not, you fall back to greedy-argmax or treat the draft as deterministic).

### The two caveats that bite a *strict* rejection sampler (both verified live)

1. **`prompt_logprobs` bypasses Automatic Prefix Caching in vLLM v1** (issue https://github.com/vllm-project/vllm/issues/18908, **closed as not-planned**). Naively re-verifying `prefix + new_draft` every round recomputes the *entire* prefix each call — a real throughput footgun in a tight draft→verify loop. **Mitigation:** keep the prefix short per call / only score the new draft window, and accept the recompute cost as the price of the no-patch path. (This is the strongest single argument for eventually preferring the llama.cpp echo+logprobs path, which uses the server's prompt cache — *once #15189 merges*.)
2. **vLLM logprobs are not raw and not bit-stable.** They are affected by sampling params, and vLLM does not guarantee identical logprobs run-to-run. For a *strictly lossless* rejection sampler you must request **raw** logprobs (`--logprobs-dtype raw_logprobs`), and even then bit-instability means strict losslessness is not guaranteed. **For greedy-argmax or "typical acceptance" (lossy) this is a non-issue.** Decide up front whether you need provable losslessness; for a daily-driver speedup you almost certainly do not.

---

## Part 3 — The realistic path for OUR case (flm-NPU draft + GPU target, Strix Halo ROCm)

### Which candidate fits

**Serve the TARGET on vLLM-ROCm (gfx1151, TheRock build) and use `prompt_logprobs` as the verifier.** Keep **`flm` on the NPU as a pure, logprob-free drafter** (matches your MEMORY note that native `flm` does pull+serve fine on Linux). Fork **`mikealanni/strix-halo-pipeline`** as the coordinator skeleton and replace its "prefill warming" trick with a real `prompt_logprobs` verify loop — which is literally what *its own roadmap* asks for.

llama.cpp-as-target is the **fallback**, *not* recommended for v1: it requires building the unmerged #15189 branch (PR #17935 is closed). Revisit it *only if* #15189 merges — at that point llama.cpp's prompt-cache-backed echo+logprobs would dodge the vLLM APC-bypass footgun and become the lower-friction verifier on this box.

### The glue you need to write (the whole project)

```
loop:
  1. NPU: flm drafts k tokens  ->  draft = [t1..tk]         (HTTP to flm on NPU)
  2. GPU: POST  prompt = accepted_prefix + draft
          with extra_body {"prompt_logprobs": N}            (HTTP to vLLM on iGPU)
  3. Read per-position target logprob for each ti
  4. Accept policy:
       - greedy/lossy:   accept ti while ti == argmax_target_i
       - lossless:       accept ti with prob min(1, p_target/q_draft); on reject,
                         resample first reject from target residual distribution
  5. Append accepted prefix (+ the one target token at the reject point) to context
  6. goto loop
```

~A few hundred lines of Python. No CUDA. No C++. The "network" is localhost: NPU `flm` server ↔ GPU vLLM server. This is the OpenAI "Predicted Outputs" / lookahead pattern, but fed by your NPU drafter instead of an n-gram.

### Does this CHANGE the earlier "3–5 day C++ patch / not worth it" verdict?

**Yes — materially.** That verdict assumed the *only* path was patching llama.cpp's HTTP layer in C++ to emit per-prompt-token logprobs (still true for the llama.cpp route — #17935 closed, #15189 unmerged). **But routing the TARGET through vLLM-ROCm removes the C++ patch entirely.** The verifier is already shipped and documented; the work drops from "3–5 day C++ kernel/server patch with upstream-review risk" to "**Python coordinator + an afternoon of ROCm plumbing.**"

**The cost did not vanish — it moved.** It moved from *algorithmic/C++ risk* to *ROCm/gfx1151 operational friction*, which is real and should not be sugar-coated:
- vLLM on gfx1151 is **not** upstream-official — you need a community TheRock build (kyuz0 toolbox is the maintained one).
- **`--enforce-eager` is mandatory** (HIP graphs freeze on gfx1151).
- **No native FP8** on gfx1151 → use **AWQ-INT4** target weights.
- **AITER attention may crash** → the kyuz0 toolbox patches it to fall back to Triton.
- **`prompt_logprobs` + APC bypass** (#18908) costs throughput in a tight loop — mitigate by minimizing re-verified prefix.
- vLLM logprobs not bit-stable → use `--logprobs-dtype raw_logprobs` and prefer greedy/lossy acceptance for v1.

Net: **the patch verdict flips from "not worth it" to "worth a spike,"** *conditional on* getting vLLM-ROCm stable on this box first. If vLLM-on-gfx1151 won't stabilize, you fall back to waiting for llama.cpp #15189 — and the old "not worth a from-scratch C++ patch" verdict re-applies.

---

## Part 4 — Next step + learning takeaways

### Next step (one concrete spike, in order)

1. **Stand up vLLM-ROCm on gfx1151** via the kyuz0 toolbox (https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes). Serve a small AWQ-INT4 target, `--enforce-eager`, `--logprobs-dtype raw_logprobs`. **Gate everything on this working** — it's the only real risk.
2. **Smoke-test the verifier:** POST a known prompt with `extra_body={"prompt_logprobs": 5}` and confirm you get a per-prompt-token logprob array back. This single curl proves or kills the whole approach in 5 minutes.
3. **Fork strix-halo-pipeline**, keep its flm-NPU drafter half, rip out "implicit verification via prefill," drop in the Part-3 verify loop with **greedy-argmax acceptance** (lossy, simplest).
4. **Measure acceptance rate and t/s** vs GPU-only. Only then consider lossless rejection sampling (needs `q_draft` from flm) or tree speculation.

### Learning takeaways

- **The verifier primitive is "score these exact tokens," and it's a one-field HTTP change, not a kernel.** `prompt_logprobs` returning the log-prob of *each supplied token* is the entire crux. A transformer already computes next-token distributions at every position for free; spec-decode is just *not discarding* the ones at draft positions.
- **Drafters need no logprobs; targets carry all the probability machinery.** Your NPU `flm` half is already correct as-is.
- **Engine choice determines whether this is a patch or glue.** llama.cpp → you must build unmerged C++ (#17935 closed, #15189 open). vLLM → already shipped; pure Python glue. Same algorithm, wildly different effort.
- **"Lossless" has a precise meaning and a precise price.** Rejection sampling (`min(1, p/q)` + residual resample) is provably distribution-identical to the target; it needs `q_draft` and bit-stable `p_target`. Greedy-argmax is trivial and robust but only matches greedy decoding. Pick lossy first.
- **On this box, the risk is ROCm operations, not the algorithm.** gfx1151 vLLM is a community/TheRock build with sharp edges (eager-only, no FP8, AITER patches, APC bypass). The hard part is keeping vLLM alive, not the spec-decode math.
- **Verify maturity claims against live sources.** One research pass asserted llama.cpp #17935 *merged*; it is **closed without merge** (checked 2026-06-21). Had we trusted it, we'd have built on a phantom feature.

### Citations
- vLLM prompt_logprobs: https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html · https://github.com/vllm-project/vllm/issues/6508 · https://github.com/vllm-project/vllm/pull/7453
- vLLM APC-bypass caveat: https://github.com/vllm-project/vllm/issues/18908
- vLLM richer spec-provenance (closed not-planned): https://github.com/vllm-project/vllm/issues/19993
- vLLM on gfx1151: https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes · https://github.com/hec-ovi/vllm-awq4-qwen · https://github.com/darnoq99/strix-halo-qwen36-awq4-dflash
- Exact-HW prior art: https://github.com/mikealanni/strix-halo-pipeline
- llama.cpp blocker (verified): https://github.com/ggml-org/llama.cpp/pull/17935 (CLOSED) · https://github.com/ggml-org/llama.cpp/issues/15189 (OPEN)
- TensorRT-LLM external draft: https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/draft_target_model/README.md
- SGLang SPECTRE RFC: https://github.com/sgl-project/sglang/issues/22044
- SpecEdge: https://github.com/kaist-ina/specedge · https://arxiv.org/abs/2505.17052
- PipeSpec: https://github.com/BradMcDanel/PipeSpec
- Apple Mirror-SD: https://arxiv.org/abs/2510.13161
- SpecExec / Sequoia (tree-spec references): https://github.com/yandex-research/specexec · https://github.com/Infini-AI-Lab/Sequoia
- llama.cpp cross-device draft (not implemented): https://github.com/ggml-org/llama.cpp/discussions/12928
