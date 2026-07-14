# strix-halo-club

Validated recipes for local LLM inference on AMD **Strix Halo** (Ryzen AI Max+
395: Radeon 8060S iGPU = gfx1151, XDNA 2 NPU, 128GB unified memory, ~122GB
usable). Inspired by [club-3090](https://github.com/noonghunna/club-3090):
recipes, not black boxes — every setting is either **validated** with committed
data or marked **INHERITED** until it earns its flag.

**TL;DR of what the data says on this hardware:**
- Big **MoE** models are the sweet spot: gpt-oss-120b decodes at ~49 tok/s; a
  198B MoE VLM runs at ~21 tok/s with MTP — dense models this size would crawl.
- **Vulkan often beats ROCm** for llama.cpp, especially at long context
  (depth 32K: 113 vs 43 tok/s pp on qwen3.6-27b). Bench both; let data pick.
- The **NPU is an offload lane, not a speed lane**: ~3.5× slower than the iGPU,
  but it leaves the GPU completely free — same unified RAM either way, just no
  GTT allocation or GPU contention, and low heat. Use native `flm`, not the
  Lemonade wrapper — [docs/npu.md](docs/npu.md) has the measured story nobody
  else documents.
- **vLLM works but underwhelms** for dense AWQ (~5.6 tok/s on a 27B) — it's
  here for the ecosystem, not the speed.
- Unified memory means **GTT, not VRAM**, is your budget (~112GB): a "1GB
  VRAM" reading is normal and harmless ([docs/hardware.md](docs/hardware.md)).

## Requirements

- Strix Halo machine (or similar gfx1151 APU) with most RAM given to GTT
  (`amdgpu.gttsize`, [docs/hardware.md](docs/hardware.md)); kernel ≥ 6.18.4
  recommended for gfx1151 stability.
- Docker + Compose v2 (recipes are compose overlays; a few run native).
- Your `render`/`video` group GIDs in `.env` (`getent group render video`).
- Disk for weights: 3–90GB per model. Recipes expect them under `MODELS_DIR`
  (set in `.env`), laid out as `<publisher>/<repo>/<file>.gguf`.
- Optional: `amdxdna` driver + [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM)
  for NPU recipes; a HuggingFace token in `.env` for vLLM recipes that download.

## Quickstart

    cp .env.example .env        # adjust GIDs/paths for your host
    ./scripts/doctor.sh         # preflight: kernel, devices, docker, memory

    # download weights for the recipe you want, e.g.:
    huggingface-cli download unsloth/Qwen3.6-27B-MTP-GGUF \
        Qwen3.6-27B-Q4_K_M.gguf --local-dir "$MODELS_DIR/unsloth/Qwen3.6-27B-MTP-GGUF"

    ./scripts/launch.sh         # interactive picker, or:
    ./scripts/launch.sh qwen3.6-27b llamacpp-rocm up
    ./scripts/verify.sh qwen3.6-27b llamacpp-rocm    # real-completion smoke test
    ./scripts/bench.sh  qwen3.6-27b llamacpp-rocm    # llama-bench → results/

## Recipes

| Model | Variant | Status | Headline |
|---|---|---|---|
| [qwen3.6-27b](models/qwen3.6-27b/) | llamacpp-rocm | benchmarked* | ~11 tok/s tg128, ~296 tok/s pp512 (depth 0) |
| [qwen3.6-27b](models/qwen3.6-27b/) | llamacpp-vulkan | benchmarked* | ~11 tok/s tg128; Vulkan wins at depth ≥4K |
| [qwen3.6-35b-a3b](models/qwen3.6-35b-a3b/) | llamacpp-rocm | draft | MoE + embedded MTP; in daily production use, not yet benchmarked here |
| [qwen3.6-35b-a3b](models/qwen3.6-35b-a3b/) | llamacpp-vulkan | draft | not yet benchmarked |
| [gpt-oss-120b](models/gpt-oss-120b/) | llamacpp-rocm | benchmarked | ~49 tok/s tg128, ~479 tok/s pp512 (depth 0) |
| [step3.7-flash](models/step3.7-flash/) | llamacpp-rocm | verified† | 198B MoE VLM @256K ctx; ~21 tok/s with MTP n=2 (+15%) |
| [minimax-m2.7-reap](models/minimax-m2.7-reap/) | llamacpp-rocm | verified† | 139B/A10B MoE @128K ctx; ~24.6 tok/s (low ctx) |
| [nex-n2-mini](models/nex-n2-mini/) | serve (native) | verified† | agent driver via ROCmFP4 fork + `<think>` shim; ~19.5 tok/s under load |
| [qwopus-mq-q5](models/qwopus-mq-q5/) | serve (native) | verified† | custom ROCmFPX MQ-Q5 quant; MTP self-draft 1.46× → ~14.8 tok/s |
| [thinkingcap-mq-q5](models/thinkingcap-mq-q5/) | serve (native) | verified† | MTP + vision in one server; ~15 tok/s tg |
| [qwen3.5-4b](models/qwen3.5-4b/) | serve (native) | benchmarked‡ | fast driver: 1.7s cold load, 186ms TTFT, ~18.8 tok/s |
| [qwen3.5-27b-awq](models/qwen3.5-27b-awq/) | vllm | benchmarked | ~5.6 tok/s (gen) |
| [qwen3.5-27b-awq](models/qwen3.5-27b-awq/) | vllm-tuned | draft | OQ#4 experiment — not yet run |
| [deepseek-v4-flash](models/deepseek-v4-flash/) | native (ds4) | benchmarked | ~7.3 tok/s (gen) |
| [llama3.2-3b-flm](models/llama3.2-3b-flm/) | lemonade (NPU) | benchmarked | ~23 tok/s bare-completion — see [docs/npu.md](docs/npu.md) before copying this |
| [qwen3-tts](models/qwen3-tts/) | rocm | verified | OpenAI-compat TTS, 9 voices, ~6GB, ~4s/request warm |

\* qwen3.6-27b numbers were taken under interactive load — treat as provisional
(the recipe README carries the same caveat).
† verified = passes launch + real-completion checks and runs in daily use;
`bench.sh` results not yet committed (the honest gap, not hidden).
‡ benchmarked via the quality/latency harness in
[reports/overnight-2026-06-22/](reports/overnight-2026-06-22/), not `bench.sh`.

There is no vLLM+Vulkan row anywhere: vLLM has no Vulkan backend. NPU rows
only exist for FLM-format models: anything else silently runs off-NPU
([docs/backends.md](docs/backends.md)).

## Validation ladder

Per recipe × variant: **draft** (config written) → **verified** (`verify.sh`
passes — a real completion, catching silent CPU fallback) → **benchmarked**
(`bench.sh` results committed to `results/`). Status lives in each recipe's
README table. Settings are marked **INHERITED** (copied from a working setup,
never A/B tested) or **validated** (tested, data committed);
[docs/open-questions.md](docs/open-questions.md) is the worklist of inherited
hypotheses — several already resolved with committed A/B data.

## Benchmark methodology

`bench.sh` runs llama-bench (pp512 / tg128 at depths 0–32K) inside the
recipe's own container and commits CSV + environment metadata to
`models/<name>/results/`. `verify.sh` asserts a real completion comes back
from the right backend. Quality grading (intelligence / tool-calling /
multi-turn) uses a separate harness; graded runs live in
[reports/](reports/) with methodology inline.

## What NOT to do on Strix Halo

Hard-won, root-caused, all documented in-repo:

- **Don't read the VRAM number and despair** — the iGPU budget is GTT
  (~112GB), not the 1GB VRAM carve-out ([docs/hardware.md](docs/hardware.md)).
- **Don't run two on-demand model managers** (llama-swap instances, etc.)
  against one unified-memory pool — OOM roulette ([stack/README.md](stack/README.md)).
- **Don't load 60GB+ MoEs with llama.cpp defaults** — `--fit on` can hang >60
  min and mmap loads degrade to ~30MB/s random reads. `--fit off --no-mmap`
  is this repo's engine default (open-questions #10).
- **Don't hammer a single `flm` NPU instance concurrently** — one execution
  slot; it crashes ([docs/npu.md](docs/npu.md)).
- **Don't bolt an MTP head onto a model post-hoc and expect production gains**
  — trained head plateaued at ~31% top-1; the full negative result is in
  [reports/bench-2026-06-18/MTP-EXPERIMENT-LOG.md](reports/bench-2026-06-18/MTP-EXPERIMENT-LOG.md).
- **Don't assume ROCm beats Vulkan** — it loses at depth on this hardware
  (open-questions #2).
- **Don't serve giant models through LM Studio here** — GTT pinning for 90GB+
  models stalls its readiness gate
  ([reports/bench-2026-06-18/NOTES-gptoss120b-rootcause.md](reports/bench-2026-06-18/NOTES-gptoss120b-rootcause.md)).

## Ports

Each recipe binds a unique port: 4810–4822 (compose recipes and native serve
scripts), 18100 (ds4), 8880 (TTS), 13305 (external Lemonade service). Before
assigning a new one: `grep -r PORT= models/*/*.conf`, check serve scripts, and
confirm with `ss -tlnp` — then take the next free number. One big model at a
time (~122GB usable); launch/verify warn when free memory looks too low.

## Layout

- `engines/` — model-independent base configs per engine/backend
  (llama.cpp ROCm, llama.cpp Vulkan, vLLM ROCm, FastFlowLM/NPU, ds4 native,
  the ROCmFP4/ROCmFPX fork recipes, MTP head training)
- `models/<name>/` — one dir per model = one recipe: README (quirks, status),
  compose overlay + `.conf` descriptor, `results/` benchmarks
- `scripts/` — doctor / launch / verify / bench
- `stack/` — llama-swap config for on-demand daily serving
- `npu-forge-workflow/` — custom fine-tunes → Q4NX → NPU, pure-Linux
- `docs/` — [hardware](docs/hardware.md) · [backends](docs/backends.md) ·
  [npu](docs/npu.md) · [quantization](docs/quantization.md) ·
  [troubleshooting](docs/troubleshooting.md) ·
  [open questions](docs/open-questions.md)
- `reports/` — the research behind the recipes: NPU findings, speculative
  decoding, MTP experiments, model-selection benchmarks

## Contributing

Issues and PRs welcome — especially benchmark results from other Strix Halo
boxes. House rule: recipes must earn their flags. New settings arrive as
INHERITED with a matching open-questions entry, or validated with committed
`results/` data. Run `./scripts/doctor.sh` and include its output in bug
reports.

## Credits

[club-3090](https://github.com/noonghunna/club-3090) for the model,
[kyuz0/amd-strix-halo-toolboxes](https://hub.docker.com/r/kyuz0/amd-strix-halo-toolboxes)
for working Vulkan images, [llm-tracker](https://llm-tracker.info) for gfx1151
ground truth, [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) for the
only Linux NPU runtime, and unsloth / bartowski / mradermacher for quants.

MIT — see [LICENSE](LICENSE).
