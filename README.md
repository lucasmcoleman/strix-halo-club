# strix-halo-club

Validated recipes for local LLM inference on AMD **Strix Halo** (Ryzen AI Max+
395: Radeon 8060S iGPU = gfx1151, XDNA 2 NPU, 128GB unified memory, ~122GB
usable). Inspired by [club-3090](https://github.com/noonghunna/club-3090).
Recipes, not black boxes: every setting is either **validated** with committed
data or marked **INHERITED** until it is tested.

Key results on this hardware:

- MoE models are the practical choice at large sizes: gpt-oss-120b decodes at
  ~49 tok/s, and a 198B MoE VLM reaches ~21 tok/s with MTP. Dense models of
  comparable size decode far slower.
- Vulkan often beats ROCm for llama.cpp, especially at long context (depth
  32K on qwen3.6-27b: 113 vs 43 tok/s pp). Bench both variants per model.
- The NPU is an offload lane, not a speed lane: roughly 3.5x slower than the
  iGPU, but it uses no GTT allocation and no GPU compute, so the GPU stays
  fully available. Use native `flm`, not the Lemonade wrapper. Details and
  measurements: [docs/npu.md](docs/npu.md).
- vLLM runs, but is slow for dense AWQ models (~5.6 tok/s on a 27B).
- The memory budget is GTT (~112GB), not VRAM. A 1GB VRAM reading is normal
  and does not limit model size ([docs/hardware.md](docs/hardware.md)).

## Requirements

- A Strix Halo machine (or similar gfx1151 APU) with most RAM assigned to GTT
  (`amdgpu.gttsize`, see [docs/hardware.md](docs/hardware.md)). Kernel 6.18.4
  or newer recommended for gfx1151 stability.
- Docker with Compose v2. Most recipes are compose overlays; a few run as
  native host processes.
- Your `render`/`video` group GIDs in `.env` (`getent group render video`).
- Disk space for weights: 3 to 90GB per model, stored under `MODELS_DIR`
  (set in `.env`), laid out as `<publisher>/<repo>/<file>.gguf`.
- Optional: the `amdxdna` driver and
  [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) for NPU recipes; a
  HuggingFace token in `.env` for vLLM recipes that download weights.

## Quickstart

    cp .env.example .env        # adjust GIDs/paths for your host
    ./scripts/doctor.sh         # preflight: kernel, devices, docker, memory

    # Load your edited .env into this shell before using MODELS_DIR.
    # Only source a file you have reviewed and trust.
    set -a
    . ./.env
    set +a
    : "${MODELS_DIR:?Set MODELS_DIR in .env first}"

    # download weights for the recipe you want, e.g.:
    huggingface-cli download unsloth/Qwen3.6-27B-MTP-GGUF \
        Qwen3.6-27B-Q4_K_M.gguf --local-dir "$MODELS_DIR/unsloth/Qwen3.6-27B-MTP-GGUF"

    ./scripts/launch.sh         # interactive picker, or:
    ./scripts/launch.sh qwen3.6-27b llamacpp-rocm up
    ./scripts/verify.sh qwen3.6-27b llamacpp-rocm    # real-completion smoke test
    ./scripts/bench.sh  qwen3.6-27b llamacpp-rocm    # llama-bench -> results/

## Recipes

| Model | Variant | Status | Headline |
|---|---|---|---|
| [qwen3.6-27b](models/qwen3.6-27b/) | llamacpp-rocm | benchmarked* | ~11 tok/s tg128, ~296 tok/s pp512 (depth 0) |
| [qwen3.6-27b](models/qwen3.6-27b/) | llamacpp-vulkan | benchmarked* | ~11 tok/s tg128; Vulkan wins at depth 4K+ |
| [qwen3.6-35b-a3b](models/qwen3.6-35b-a3b/) | llamacpp-rocm | draft | MoE with embedded MTP; in daily production use, not yet benchmarked here |
| [qwen3.6-35b-a3b](models/qwen3.6-35b-a3b/) | llamacpp-vulkan | draft | not yet benchmarked |
| [gpt-oss-120b](models/gpt-oss-120b/) | llamacpp-rocm | benchmarked | ~49 tok/s tg128, ~479 tok/s pp512 (depth 0) |
| [step3.7-flash](models/step3.7-flash/) | llamacpp-rocm | verified† | 198B MoE VLM at 256K ctx; ~21 tok/s with MTP n=2 (+15%) |
| [minimax-m2.7-reap](models/minimax-m2.7-reap/) | llamacpp-rocm | verified† | 139B/A10B MoE at 128K ctx; ~24.6 tok/s (low ctx) |
| [nex-n2-mini](models/nex-n2-mini/) | serve (native) | verified† | agent driver via ROCmFP4 fork with a `<think>` shim; ~19.5 tok/s under load |
| [qwopus-mq-q5](models/qwopus-mq-q5/) | serve (native) | verified† | custom ROCmFPX MQ-Q5 quant; 1.46x MTP speedup, ~14.8 tok/s |
| [thinkingcap-mq-q5](models/thinkingcap-mq-q5/) | serve (native) | verified† | MTP and vision in one server; ~15 tok/s tg |
| [qwen3.5-4b](models/qwen3.5-4b/) | serve (native) | benchmarked‡ | fast driver: 1.7s cold load, 186ms TTFT, ~18.8 tok/s |
| [laguna-s21](models/laguna-s21/) | serve (native) | benchmarked | 118B/A8B MoE (ROCmFP4) on a Vulkan runtime, 128K ctx; ~27.4 tok/s probe, 29.4 tok/s gen |
| [fable-fusion-711](models/fable-fusion-711/) | serve (native) | benchmarked | Qwen3.6-27B Q6_K stock; MTP variant removed after OQ#17 (speed-indistinguishable); ~6.3 tok/s probe |
| [qwen3.5-27b-awq](models/qwen3.5-27b-awq/) | vllm | benchmarked | ~5.6 tok/s (gen) |
| [qwen3.5-27b-awq](models/qwen3.5-27b-awq/) | vllm-tuned | benchmarked | OQ#4 run 2026-07-14: ~3.0 tok/s probe vs ~5.5 baseline; do not promote |
| [qwen3-reranker-8b](models/qwen3-reranker-8b/) | llamacpp-rocm | verified† | Cohere-style /v1/rerank for RAG (OpenWebUI via LiteLLM infinity); Q8_0, port 4818 |
| [deepseek-v4-flash](models/deepseek-v4-flash/) | native (ds4) | benchmarked | ~7.3 tok/s (gen) |
| [llama3.2-3b-flm](models/llama3.2-3b-flm/) | lemonade (NPU) | benchmarked | ~23 tok/s bare-completion; read [docs/npu.md](docs/npu.md) first |
| [qwen3-tts](models/qwen3-tts/) | rocm | verified | OpenAI-compatible TTS, 9 voices, ~6GB, ~4s per request warm |

\* Taken under interactive load; treat as provisional. The recipe README
carries the same caveat.
† Passes launch and real-completion checks and runs in daily use, but
`bench.sh` results are not yet committed.
‡ Benchmarked with the quality/latency harness in
[reports/overnight-2026-06-22/](reports/overnight-2026-06-22/), not `bench.sh`.

There is no vLLM+Vulkan variant because vLLM has no Vulkan backend. NPU rows
exist only for FLM-format models; anything else silently runs off-NPU
([docs/backends.md](docs/backends.md)).

## Validation ladder

Per recipe and variant: **draft** (config written), then **verified**
(`verify.sh` passes: a real completion, catching silent CPU fallback), then
**benchmarked** (`bench.sh` results committed to `results/`). Status lives in
each recipe's README table. Settings are marked **INHERITED** (copied from a
working setup, never A/B tested) or **validated** (tested, data committed).
[docs/open-questions.md](docs/open-questions.md) is the worklist of inherited
hypotheses; several are already resolved with committed A/B data.

## Benchmark methodology

`bench.sh` runs llama-bench (pp512 / tg128 at depths 0 to 32K) inside the
recipe's own container and commits CSV and environment metadata to
`models/<name>/results/`. `verify.sh` asserts a real completion comes back
from the right backend. Quality grading (intelligence, tool-calling,
multi-turn) uses a separate harness; graded runs live in
[reports/](reports/) with methodology inline.

## Known pitfalls on Strix Halo

Each of these is documented in this repo with a root cause:

- The iGPU memory budget is GTT (~112GB), not the small VRAM carve-out
  ([docs/hardware.md](docs/hardware.md)).
- Do not run two on-demand model managers (for example two llama-swap
  instances) against one unified-memory pool; they will OOM the box
  ([stack/README.md](stack/README.md)).
- Do not load 60GB+ MoEs with llama.cpp defaults: `--fit on` can hang for
  over an hour and mmap loading degrades to ~30MB/s random reads.
  `--fit off --no-mmap` is this repo's engine default (open-questions #10).
- Do not send concurrent request bursts to a single `flm` NPU instance. The
  NPU has one execution slot and `flm` crashes under concurrent load
  ([docs/npu.md](docs/npu.md)).
- Training an MTP draft head for a model that shipped without one did not
  reach production quality; the head plateaued at ~31% top-1
  ([reports/bench-2026-06-18/MTP-EXPERIMENT-LOG.md](reports/bench-2026-06-18/MTP-EXPERIMENT-LOG.md)).
- Do not assume ROCm beats Vulkan; it loses at depth on this hardware
  (open-questions #2).
- Do not serve 90GB+ models through LM Studio on this platform; GTT pinning
  stalls its readiness gate
  ([reports/bench-2026-06-18/NOTES-gptoss120b-rootcause.md](reports/bench-2026-06-18/NOTES-gptoss120b-rootcause.md)).

## Ports

Each recipe binds a unique port: 4810 to 4822 (compose recipes and native
serve scripts), 18100 (ds4), 8880 (TTS), 13305 (external Lemonade service).
Before assigning a new one, run `grep -r PORT= models/*/*.conf`, check the
serve scripts, and confirm with `ss -tlnp`, then take the next free number.
One big model at a time (~122GB usable); launch and verify warn when free
memory looks too low.

## Layout

- `engines/`: model-independent base configs per engine/backend (llama.cpp
  ROCm, llama.cpp Vulkan, vLLM ROCm, FastFlowLM/NPU, ds4 native, the
  ROCmFP4/ROCmFPX fork recipes, MTP head training)
- `models/<name>/`: one directory per model = one recipe: README (quirks,
  status), compose overlay plus `.conf` descriptor, `results/` benchmarks
- `scripts/`: doctor / launch / verify / bench
- `stack/`: llama-swap config for on-demand daily serving
- `npu-forge-workflow/`: custom fine-tunes to Q4NX to NPU, pure Linux
- `docs/`: [hardware](docs/hardware.md) · [backends](docs/backends.md) ·
  [npu](docs/npu.md) · [quantization](docs/quantization.md) ·
  [troubleshooting](docs/troubleshooting.md) ·
  [open questions](docs/open-questions.md)
- `reports/`: the research behind the recipes: NPU findings, speculative
  decoding, MTP experiments, model-selection benchmarks

## Contributing

Issues and PRs welcome, especially benchmark results from other Strix Halo
machines. New settings arrive either as INHERITED with a matching
open-questions entry, or validated with committed `results/` data. Run
`./scripts/doctor.sh` and include its output in bug reports.

## Credits

[club-3090](https://github.com/noonghunna/club-3090) for the repo structure
and approach,
[kyuz0/amd-strix-halo-toolboxes](https://hub.docker.com/r/kyuz0/amd-strix-halo-toolboxes)
for working Vulkan images, [llm-tracker](https://llm-tracker.info) for gfx1151
data, [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) for the only
Linux NPU runtime, and unsloth / bartowski / mradermacher for quants.

MIT license; see [LICENSE](LICENSE).
