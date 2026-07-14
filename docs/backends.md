# Backend decision guide

| Backend | Engines | Needs | When |
|---|---|---|---|
| ROCm/HIP | llama.cpp, vLLM, ds4 | /dev/kfd + renderD128, gfx1151 toolchain | default for engines that require it (vLLM, ds4); llama.cpp: bench it |
| Vulkan (RADV) | llama.cpp | /dev/dri only | often FASTER than HIP on gfx1151 (llm-tracker data); most robust |
| NPU (XDNA 2) | FastFlowLM (`flm`) native | amdxdna module (/dev/accel/accel0) | small models, low power, no GTT/GPU contention (same unified RAM) — the concurrent offload lane. See docs/npu.md |
| CPU | anything | — | last resort / broken-GPU fallback |

Rules of thumb:
- llama.cpp: never assume ROCm wins — run `bench.sh <model> llamacpp-rocm` AND
  `llamacpp-vulkan`, commit both, let data pick.
- vLLM has no Vulkan path: ROCm or nothing.
- NPU: use native `flm` directly. The Lemonade wrapper broke pulls and
  tool-calling on Linux in our testing (docs/npu.md has the evidence); if you
  do route through Lemonade, only `-FLM` model names execute on the NPU —
  anything else silently falls back off-NPU.
- NPU tool-calling only works with Qwen-family models (FLM doesn't parse other
  models' tool templates) — docs/npu.md.
- HSA_OVERRIDE_GFX_VERSION=11.5.1 A/B tested (open-questions #1): NOT required
  on current full-rocm images, kept as a harmless stabiliser.
