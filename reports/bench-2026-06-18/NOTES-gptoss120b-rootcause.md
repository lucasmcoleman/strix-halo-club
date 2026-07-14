# gpt-oss-120b-derestricted — root cause (sub-agent diagnosis, 2026-06-19 ~01:00)

Ran manually with `/usr/bin/time -v` on a fully idle box (106GB free). **Not OOM, not slow byte-load, not a generation bug:**

- **Bytes load fast:** 63GB → ~96% in ~2.5 min, fully resident (~94–109GB peak, swap stable).
- **Stalls at 98–99% for ~7 min** in the final **KV-cache / GTT-pinning / warmup** stage. CPU ~10% (39s user + 23s sys over 603s wall) → the process is **blocked waiting on GPU/GTT memory pinning**, not computing (3.37M voluntary ctx switches).
- **Dies at exactly 10:03 wall** with: `llama-server did not become healthy: healthCheck 503 {"Loading model"}` → exit 1.

## Root cause
**LM Studio's internal ~600s engine health-check deadline.** lms kills the engine because the 63GB MXFP4's GTT-pinning finalization exceeds 600s. This is **lms's own limit, independent of the shell/`lms load` timeout** — so the harness's longer timeouts don't help. Reproduced identically across attempts (same 503, same ~10-min mark). My earlier "loads to 74GB then won't generate" was this same thing: it never reached a *healthy/ready* state; the resident bytes were a load that lms then killed/unloaded.

## Implications
- gpt-oss-120b-derestricted is **un-capturable via LM Studio on gfx1151** unless LM Studio's engine health-check timeout is raised (NOT exposed via `lms load` flags — likely an LM Studio app/server setting to investigate).
- The **clean gpt-oss-120b** (Phase 2) is also 63GB MXFP4 → **may hit the same GTT-pinning wall.** If it does: investigate raising LM Studio's healthcheck/load timeout (check `~/.lmstudio` settings / server config), OR serve gpt-oss-120b via llama-swap/llama.cpp directly (bypassing LM Studio's healthcheck gate) — the load itself is fine, only LM Studio's readiness gate fails.

## LM Studio healthcheck timeout is NOT configurable (checked 2026-06-19)
`~/.lmstudio/settings.json` only exposes `jitModelTTL.ttlSeconds: 300` (the 5-min auto-unload) — no
load/healthcheck/engine timeout key. The ~600s healthcheck deadline is hardcoded in LM Studio's engine.
So **any LM Studio model whose GTT-pinning finalization exceeds ~600s is un-capturable via lms on gfx1151.**

### Implication for the overnight run (IMPORTANT for the morning)
- **Likely to capture:** ds4 (llama-swap, ~170s) + qwen3.5-27b-awq (vLLM via llama-swap) — neither goes
  through LM Studio's healthcheck gate.
- **Likely to FAIL the same 600s wall:** qwen3.5-122b-a10b (~78GB) + mistral-medium-3.5-128b (~78GB) +
  the clean gpt-oss-120b (~63GB) — all large LM Studio models. (gemma-4-31b @21GB loaded fine earlier;
  the wall is for the big ones.)
- **Workaround to actually capture the giants:** serve them via **llama.cpp/llama-swap** (point a recipe at
  the GGUF in `/server/ai/models/`), which has no 600s healthcheck kill — the load itself is fine, only
  LM Studio's readiness gate fails. This is a per-model recipe build; a follow-up task —
  set it up at a check-in if the giants indeed fail.

## Confirmed working from the sub-agent run
- **ds4** loads fast (170.8s) — capturable (overnight run redoing it).
