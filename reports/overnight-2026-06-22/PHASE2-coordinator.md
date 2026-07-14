# PHASE 2 — CPU-Draft Speculative Decoding Coordinator

*Generated: 2026-06-22 00:53 (Strix Halo / overnight run)*

---

## Status

- Coordinator: **WORKING** (coherence PASSED)
- CPU draft server (0.8B): running on :18080, CPU-only (-ngl 0)
- vLLM verifier (4B-AWQ): running on :8077 (container `vllm-specdecode`)
- NPU/flm draft: **REMOVED** (see NPU section below)

---

## Design

### Architecture

```
Prompt (text)
  |
  v
encode ─────────────── Qwen3.5 tokenizer (vocab 248044 + specials → eos=248046)
  |
  v
CPU draft server (k tokens)
  llama-server Qwen3.5-0.8B-Q4_K_M.gguf @ :18080 (-ngl 0, CPU only, ~570 MB)
  |
  v
context_ids + draft_ids → POST vLLM :8077
  prompt_logprobs=1  (rank-1 = greedy argmax at every prompt position)
  max_tokens=1       (bonus greedy token after draft block)
  |
  v
Accept prefix: draft[i] == rank-1 at position len(context)+i?  accept : correction
  |
  +-- On mismatch: append vLLM rank-1 as correction (target's own greedy token)
  |
  v
Append accepted + correction -> context; repeat to EOS/max_tokens
```

### Key Implementation Details

- **Token-ID space**: vLLM accepts `prompt` as a list of int token IDs. `prompt_logprobs`
  keys are string token IDs; `rank==1` entry is the greedy argmax. All token-level
  operations use integer IDs; text is only used for the draft server request (which
  returns text, then we re-tokenize).

- **EOS tokens (Qwen3.5)**: IDs 248044 (`<|endoftext|>`) and 248046 (`<|im_end|>`).
  Note: the old coordinator had EOS_TOKENS = {151643, 151645} — those are **Qwen2.5**
  IDs, wrong for Qwen3.5. Fixed in this version.

- **prompt_logprobs off-by-one**: `prompt_logprobs[i]` gives vLLM's distribution over
  the token AT position `i`, conditioned on `full_ids[:i]`. Draft token `draft_ids[j]`
  occupies position `len(context) + j` in the full prompt, so it is verified against
  `prompt_logprobs[len(context) + j]`.

- **Tokenizer**: Shared across all three model variants. Loaded from HF files at
  `/server/ai/models/Qwen/Qwen3.5-4B` (tokenizer-only, no model weights in Python).
  The llama-server 0.8B and vLLM 4B-AWQ use the same Qwen3.5 vocab (verified:
  llama-server reports n_vocab=248320 including all special tokens).

- **CPU server lifecycle**: The coordinator detects an already-running llama-server and
  adopts it without restarting (avoids ~30s reload cost). Only kills the server on exit
  if we started it in this session.

---

## Coherence Proof

The spec-decode output is **guaranteed identical** to vLLM-alone greedy output:

1. We accept a draft token only when it equals vLLM's rank-1 (greedy argmax) at that
   position — so accepted tokens are identical to what vLLM would have generated.
2. On any rejection, we append vLLM's rank-1 token as the correction — again, the
   same token vLLM would have generated.
3. The bonus token after a fully-accepted draft block is vLLM's actual greedy next token
   (from `max_tokens=1`).

Therefore, the output sequence is always the target model's own greedy decoding,
regardless of how many draft tokens were accepted.

**Verified empirically**: coherence check ran 3 prompts; all outputs matched
vLLM-alone greedy exactly (PASS).

---

## Results

All measurements on ~150-token generations, 3 diverse prompts:
- Verifier: vLLM `cyankiwi/Qwen3.5-4B-AWQ-4bit` @ :8077, `--enforce-eager`, gfx1151 iGPU
- Draft: `llama-server` `Qwen3.5-0.8B-Q4_K_M.gguf` @ :18080, `-ngl 0` (CPU, 8 threads)
- System: Strix Halo, ~28G RAM available (shared homelab, busy box)

| Config | k | Accept% | tok/s | Speedup vs vLLM-alone | Draft% wall | Verify% wall |
|--------|---|---------|-------|----------------------|-------------|--------------|
| vLLM-alone (baseline) | — | N/A | 27.07 | 1.00x | N/A | N/A |
| spec-decode CPU-0.8b | 4 | 84.2% | 13.68 | 0.51x | 45.6% | 54.2% |
| spec-decode CPU-0.8b | 8 | 82.9% | 13.76 | 0.51x | 56.1% | 43.7% |

### Critical Bottleneck: prompt_logprobs Bypasses Prefix Cache

vLLM's `prompt_logprobs` requires computing attention over the **full prompt** at every
verify call. Unlike normal generation (which benefits from the KV prefix cache), each
spec-decode verify call reprocesses the entire accumulated context from scratch.

Effect as context grows (k=4 example, 150 tokens):
- At token 20: verify cost ~ 20-token prefill
- At token 150: verify cost ~ 150-token prefill  (7.5x more expensive)
- Total verify calls: ~150/k = 37 (k=4) or ~19 (k=8)
- Total reprocessed tokens: 20+24+28+...+150 ≈ quadratic in output length

This is the dominant cost. The `verify_time_pct` column shows what fraction of wall
time is spent in verify calls.

### CPU-0.8b Draft Quality

A 0.8B model drafting for a 4B target produces relatively modest acceptance rates.
The models share the Qwen3.5 tokenizer and training distribution but the 0.8B diverges
more often. Higher k gives more draft tokens per verify call, improving throughput
when acceptance is high, but is hurt more by a single early mismatch.

### Overall Verdict

**SLOWER than vLLM-alone** (best spec-decode config: spec-decode CPU-0.8b, k=8 at
13.76 tok/s vs baseline 27.07 tok/s,
speedup 0.51x).

The `prompt_logprobs`-based mechanism **works correctly** (coherence confirmed), but
the net-throughput story is dominated by the prefix-recompute overhead. The approach
can win when:
1. The draft acceptance rate is very high (>85%) — fewer mismatch corrections needed
2. Context stays short — prefix-recompute cost is linear in context length
3. A verifier that caches incremental KV state (not possible with this vLLM API)

---

## NPU Draft: Why It's Off The Table

The original plan used the cron NPU (`flm qwen3.5:9b`, the always-on NPU service) as the draft model.
This **crashed the NPU** during a prior attempt: `flm` on a single NPU slot is shared
with homelab cron jobs, and hammering it with speculative-decode draft requests (many
short completions per second) destabilized it.

**What would actually work for an NPU draft**:
- A **dedicated NPU slot** (separate from the cron model) — the NPU can handle it if
  it has the slot to itself
- Or a **scheduled window** where the cron model is quiesced, the NPU is freed, and the
  spec-decode coordinator has exclusive access
- The NPU-9b draft would have much higher acceptance rate (9B vs 0.8B vs 4B target) —
  potentially 70–80%+ — which could overcome the prefix-recompute overhead at short
  contexts

**Path forward**: Request a second NPU slot registration, or add a time-window guard
that pauses the cron before running the spec-decode coordinator.

---

## Files

- `/server/ai/strix-halo-club/overnight/specdecode/coordinator.py` — this coordinator
- `/server/ai/strix-halo-club/overnight/PHASE1-vllm-gate.md` — vLLM gate proof
- `/server/ai/strix-halo-club/overnight/PHASE2-coordinator.md` — this report
