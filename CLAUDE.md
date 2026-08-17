# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Validated recipes for local LLM inference on AMD Strix Halo (gfx1151 iGPU +
XDNA 2 NPU, 128GB unified memory). There is no application to build and no
test suite; the product is recipes (configs + docs) and the scripts that
validate them. `verify.sh` is the test runner.

## Commands

```bash
./scripts/doctor.sh                          # preflight: kernel, devices, docker, GTT, memory
./scripts/launch.sh <model> <variant> up     # start one recipe (down to stop)
./scripts/verify.sh <model> <variant>        # smoke test: real completion, fails on silent CPU fallback
./scripts/bench.sh  <model> <variant>        # llama-bench -> models/<model>/results/*.csv + .meta

# recipe plumbing (what the scripts do internally):
source scripts/lib.sh
list_recipes                                 # every "<model> <variant>" with a .conf
load_recipe <model> <variant>                # sources models/<model>/<variant>.conf, resolves COMPOSE_FILE
```

Verifying a single recipe = `verify.sh <model> <variant>`. Only one large
model fits at a time (~112GB GTT); check `free -g` and the recipe's
`MIN_FREE_GB` before launching anything big.

## Architecture

**Recipe = engine base + model overlay + descriptor.** `engines/<engine>/*.yml`
holds model-independent compose bases (llama.cpp ROCm/Vulkan, vLLM). Each
`models/<name>/` pairs a `<variant>.yml` compose overlay with a `<variant>.conf`
descriptor that `scripts/lib.sh:load_recipe()` sources. `.conf` sets `TYPE`:
- `compose`: docker compose lifecycle (needs `<variant>.yml`, or `COMPOSE_FILE=` override, e.g. qwen3-tts)
- `native`: host process with pidfile under `.run/` (ds4), or a `serve.sh`/`stop.sh` pair launched by llama-swap
- `external`: pre-existing service; scripts only health-check and route (lemonade/NPU)

**Sampler recipes:** declared in `sampler.conf` per model dir (temp/top_p/top_k/
min_p/presence/repeat + `SAMPLER_SOURCE_URL`, or `SAMPLER_MODE=external|
none-published`). Gated by `verify.sh`, drift-checked weekly by
`scripts/check_sampler_drift.sh` (hooked into `weekly_chat_template_sync.sh`,
logs to `/server/ai/sampler_drift.log`).

**Validation ladder (enforced vocabulary):** `draft` (config written) ->
`verified` (`verify.sh` passes) -> `benchmarked` (`bench.sh` results committed
to `results/`). Settings are `INHERITED` (copied, untested) or `validated`
(A/B data committed). `docs/open-questions.md` is the numbered worklist of
inherited hypotheses; other files cross-reference entries as `OQ#n`. Never
upgrade a status without the corresponding artifact.

**Clone-not-vendor:** third-party engine forks are never committed. Gitignored
clone locations with tracked patch files and clone/build instructions:
`engines/rocmfp4-llama-src/` and `engines/rocmfpx-src/` (see
`engines/rocmfp4-llama/README.md`), `models/qwen3-tts/.build/` (see its
README), and the FLM_Q4NX_Converter fixes in
`npu-forge-workflow/flm-q4nx-converter-fixes.patch`.

**Host-override pattern:** committed scripts and compose files use portable
defaults (script-relative paths, `MODELS_DIR`, env-overridable binaries).
Host-specific values live in gitignored `.local.env` files next to serve
scripts (`PYTHON_BIN`, `ROCMFPX_BIN`) and `docker-compose.local.yml` overlays
(private docker networks). Keep this invariant: never hardcode a host path in
a tracked file when an env default exists.

**Ports are unique per recipe:** 4810-4822 for recipes, 18100 (ds4), 8880
(TTS), 13305 (external Lemonade). Before assigning one:
`grep -r PORT= models/*/*.conf`, check `serve.sh` scripts and
`stack/llama-swap.yaml`, confirm with `ss -tlnp`, take the next free number.

**NPU (XDNA 2):** use native `flm` (FastFlowLM), not the Lemonade wrapper;
tool-calling on FLM works only with Qwen-family models; the NPU has a single
execution slot and `flm` crashes under concurrent request bursts. Details and
evidence: `docs/npu.md`. Custom-model conversion pipeline:
`npu-forge-workflow/`.

## Operational cautions (live host)

Several recipes run in production on the reference host, launched directly
from this repo's files by an external llama-swap instance: the serve scripts
in `models/{nex-n2-mini,qwopus-mq-q5,thinkingcap-mq-q5,qwen3.5-4b}/` and the
compose files of step3.7-flash, minimax-m2.7-reap, qwen3.6-27b,
qwen3.6-35b-a3b, qwen3-tts. Do not change their ports, resolved default paths,
or runtime flags without checking what is live (`ss -tlnp`, `docker ps`).
Changed defaults must still resolve to the same values on the reference host
(via `.local.env` or env fallbacks). Never kill a running `flm` service or
share its port. Do not run a second on-demand model manager against the GPU.

`reports/` contains dated research records; fix factual errors if found, but
do not rewrite their voice or update them to reflect later findings (newer
reports supersede older ones; `hermes-npu-findings` vs `hermes-npu-flm-report`
is the pattern). `overnight/` and `reports/bench-2026-06-18/` non-markdown
content are gitignored working data.

## Style

- No em dashes anywhere in docs; use colons, semicolons, commas, or parentheses.
- Plain factual register; no narrative flourishes. Empty table cells are `n/a`.
- Neutral voice: "the reference host", not "my box"; instructional "your host"
  for the reader is fine.
- Claims carry numbers and a source (a recipe README table, a `results/` file,
  or a `reports/` document).

## Git

- The `.gitignore` is load-bearing: it keeps ~100GB of training checkpoints,
  model binaries (`*.gguf` etc.), vendored clones, and local working dirs out
  of the repo. Do not weaken it, and never `git add -f` ignored paths.
- Only `main` is ever pushed. Local branches and local-only files must stay
  local; this repo is public.
- Commit benchmark results (`results/*.csv` + `.meta`) with the status change
  they justify.
