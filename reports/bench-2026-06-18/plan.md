# Implementation plan — Hermes daily-driver benchmark

## Artifacts
- `bench.py` — backend-agnostic OpenAI driver: streaming TTFT (+reasoning), prefill/decode tok/s at
  ctx depths, needle retrieval, intelligence suite, tool-calling suite (single/extract/no-spurious/
  select/nested/parallel/multi-turn). Writes `raw/<label>.json` + transcripts. Grading left null.
- `orchestrate.py` — sequential capture. ensure_idle() unloads all 3 backends + waits for RAM recovery;
  per-backend load (timed); mem sampling via host `free`; runs bench.py; writes `raw/<label>.meta.json`.
- `matrix.json` — 16 entries, Tier-1 first, per-model ctx/depths.
- Grading + synthesis run as **workflows** after capture.

## Phases (workflows in sequence; me in the loop between)
1. **Eval design (workflow)** ✅→ bake suite into bench.py.
2. **Smoke test** — gpt-oss-20b @ LM Studio end-to-end; sanity-check json + tool parsing + timings.
3. **Capture (background, serial)** — `orchestrate.py`; ~3–4 h unattended. Monitor for stalls/OOM.
4. **Grade (workflow)** — parallel per-model grading of intelligence + tool-calling from transcripts;
   multi-lens adversarial verification of borderline scores; deterministic auto-checks merged in.
5. **Synthesize (workflow)** — weighted scoring, memory-vs-context curves (arch-computed KV anchored to
   measured load), per-dimension ranks, primary+fallback rec, serving configs, tuning levers.
6. **Report + restore** — write `hermes-daily-driver-2026-06-18.md`; restore backends to normal idle;
   ping user.

## Risk controls
- Single-GPU serial; never two backends loaded at once (ensure_idle between every model).
- Continue-on-error per model; per-step timeouts; full `capture.log`.
- Giants (122B/128B/120B) loaded at reduced ctx (16–32K) to stay within the ~112GB GTT.
- Reasoning models: capture `reasoning_content` separately; give generous max_tokens so answers aren't
  truncated by thinking; TTFT reported both as first-visible and first-any token.
- Memory comparison notes per-model ctx_load (llama-swap recipes use their deployed ctx; LM Studio
  loaded at a fixed bench ctx) so footprints are interpreted apples-to-apples-aware.
- Restore: reload nothing by default (idle-on-demand is the normal state); leave llama-swap/LMS as found.
