# ling-3.0-flash: inclusionAI Ling-3.0-flash, ROCmFP4-STRIX-MTP Q4_0

**Status: verified** (validation ladder: draft -> verified -> benchmarked;
the canonical bench is still outstanding, see below)

> **2026-08-14 afternoon: VERIFIED, canonical bench still pending.**
> The model loaded and served correctly through the llama-swap alias: coherent
> output, `reasoning_content` populated, no token corruption, 63 GiB GTT for
> the 64.9 GiB file, roughly 70 s cold load, RSS 48 GiB. MTP speculative
> decoding works: `common_speculative_state_draft_mtp` initialised (n_max 2,
> p_min 0.50, n_embd 2560) and drafted 10 of 10 accepted at 44.34 tok/s
> generation, 82.7 tok/s prefill. Those speed figures are a 15-token response
> to a 27-token prompt, not the canonical prompt, so they are indicative only
> and are not recorded as a benchmark row.
>
> **Then rapid reload attempts wedged the GPU.** Three consecutive
> `vk::DeviceLostError` (`vk::Queue::submit: ErrorDeviceLost`) followed by
> llama-server hung in unkillable D-state holding 65 GiB of GTT until reboot,
> with hung_task traces in `amdgpu_cs_ioctl`. Rules that follow, now enforced
> by `scripts/large-model-guard.sh`:
>
> 1. Never re-trigger this load in quick succession. Churning a 60 GiB+ Vulkan
>    allocation kills the device. A failed load means read `serve.log` and
>    diagnose, not retry.
> 2. `vk::DeviceLostError` is a stop condition, not a transient.
> 3. Bench through llama-swap on :4004, never the upstream port. A direct
>    request to :4829 is invisible to llama-swap, so the next routed request
>    evicts the model mid-run.
>
> Full incident and the Vulkan-vs-HIP decision record are in the
> `local-model-evaluation` skill's `bench-history.md`.
>
> **2026-08-14 morning: first-load OOM.** The initial config used `--no-mmap`
> (the quant author's HIP advice). On the Vulkan path that double-buffers
> (host staging plus GTT) and drove GTT to 101 GiB, OOMing the box and killing
> the Hermes gateway. Fixed: default mmap plus `--fit off`.

inclusionAI Ling-3.0-flash: 124B total, 5.1B active MoE, `bailingmoe3` arch,
native hybrid linear attention (35 KDA layers interleaved 5:1 with 7 gated MLA
layers), 512 routed experts (8 active plus 1 shared), 256K context training,
MTP/NextN trained in. Thinking mode is on by default (`ling3` reasoning
format); disable per request with
`chat_template_kwargs: {"enable_thinking": false}`. Recommended sampling from
the model card: temp 0.6, top_p 0.95, top_k 20.

## Quant

`raulvidis/Ling-3.0-flash-ROCmFP4-STRIX-MTP-GGUF`: Q4_0_ROCMFP4_STRIX, 69.7 GB
in 2 shards (sizes byte-verified against the Hub) at
`/server/ai/models/raulvidis/Ling-3.0-flash-ROCmFP4-STRIX-MTP-GGUF/`.
Chosen over the AtomicChat AD line, which publishes better KL controls,
because it is the only quant that both:

1. **preserves the MTP head** at Q8_0 (standard converters drop it), enabling
   `draft-mtp` speculative decode. The quant author measured 90 to 95 percent
   acceptance and 45 to 50 tok/s decode against roughly 37 plain, on Strix
   Halo HIP.
2. **bakes in SwiGLU clamp metadata** (`bailingmoe3.swiglu_clamp_*`). Ling is
   trained with clamped SwiGLU in late layers; without the clamps, GGUF
   inference deterministically corrupts occasional tokens.

## Engine

`engines/rocmfpx-ling-src/`: clone of charlie12345/ROCmFPX, the maintained
ROCmFPX continuation, where bailingmoe3 and MTP landed in PRs #56 and #57
(merged 2026-08-06). Built **Vulkan-only** at `build-ling-strix-vulkan/`,
the same pattern as laguna-s21.

HIP was not tried, as a constraint rather than a preference: the live HIP
engine (`rocmfp4-llama-src` b9311) has no bailingmoe3 symbols, HIP builds on
the reference host are blocked (`/opt/rocm` resolves to 7.2.2, which has no
`libamdhip64.so` and no `hip-config.cmake`), and the fork's HIP build script
expects rocWMMA headers at a path that does not exist here. Unlike ds4's
MXFP4, which is CUDA and Metal only by design, this fork's
`build-strix-rocmfp4-mtp.sh` sets `GGML_HIP=ON` with ROCmFP4 decode tuning, so
HIP kernels for these tensor types probably do exist; that is unverified only
because the toolchain will not build. A HIP build is worth queuing as a
separate gated task, motivated by the Vulkan device-loss instability rather
than by speed.

Rebuild:

```bash
cd engines/rocmfpx-ling-src
python3 -m venv /tmp/ninjaenv && /tmp/ninjaenv/bin/pip install ninja  # PATH ninja is the depot_tools shim, not real
cmake -S . -B build-ling-strix-vulkan -G Ninja \
  -DCMAKE_MAKE_PROGRAM=/tmp/ninjaenv/bin/ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_HIP=OFF -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_WEBUI=OFF -DLLAMA_BUILD_TESTS=OFF
PATH=/tmp/ninjaenv/bin:$PATH cmake --build build-ling-strix-vulkan -j$(nproc) \
  --target llama-server llama-cli llama-bench
# The vulkan-shaders-gen ExternalProject re-resolves `ninja` from PATH, so the
# PATH prefix is needed on the build step; configuring alone is not enough.
```

## Serving

`serve.sh` on port 4829: ctx 131072, `-ngl 999`, `--fit off` (the auto-fitter
aborts at this size), default mmap, flash attention on,
`--spec-type draft-mtp` with n-max 2 / n-min 0 / p-min 0.5, sampling per the
model card. Launched on demand by the external llama-swap
(`gpu-exclusive-heavy` group, ttl 1800). Engine stderr goes to `serve.log`,
because llama-swap discards upstream output; the redirect is placed so the
script still `exec`s llama-server directly, which keeps llama-swap's SIGTERM
reaching the engine and avoids the GEM leak that abnormal death causes.

Startup is gated by `scripts/large-model-guard.sh`: a device-lost latch, a
180 s reload cooldown, and an 85 GiB MemAvailable floor. `MIN_FREE_GB=80` in
`serve.conf` is the descriptor's own figure for the repo scripts.

## Open questions

- Canonical-prompt bench and a real MTP acceptance rate over a long
  generation. Blocked on a clean GPU window.
- Settings INHERITED from the quant author's HIP config, not yet A/B validated
  on the Vulkan backend: spec-draft n-max 2, p-min 0.5, and the 131072 ctx
  lane. `n_parallel` resolves to 4 slots with `kv_unified`; whether a single
  slot serves better here is untested.
- Whether a HIP build is more stable than Vulkan for this model, per the
  Engine section.
