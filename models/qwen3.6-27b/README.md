# Qwen3.6-27B (MTP, vision)

Dense 27B with embedded MTP draft head (single GGUF) + vision projector.
Source: unsloth/Qwen3.6-27B-MTP-GGUF, Q4_K_M (~17GB) + mmproj-F32.

| Variant         | Status      | Headline          | Notes |
|-----------------|-------------|-------------------|-------|
| llamacpp-rocm   | benchmarked | ~11 tok/s (tg128) | ROCm GPU confirmed; seeded from production MTP config (in daily use) |
| llamacpp-vulkan | benchmarked | ~11 tok/s (tg128) | Vulkan GPU confirmed; kyuz0 community image (upstream broken); see Quirks |

## Quirks
- MTP `--spec-draft-n-max 3` gives ~1.81x on this exact model/quant (upstream
  blog benchmark; ROCm). 35B-A3B sibling uses n=2: the MoE MTP head behaves
  differently.
- **MTP on Vulkan (2026-06-12)**: `--spec-type draft-mtp --spec-draft-n-max 3` works
  correctly on the Vulkan backend with the kyuz0 image. No startup errors, verify passed,
  open-questions #7 resolved.
- 262144 ctx with q8_0 KV: INHERITED; KV quality vs f16 quality/speed never A/B tested (open-questions #3).
- Vision inputs go through --mmproj; not exercised by verify.sh yet.
- **Vulkan history**: upstream `ghcr.io/ggml-org/llama.cpp:server-vulkan` / `:full-vulkan`
  images are broken on gfx1151: `GGML_BACKEND_DL=ON` causes dlopen of `libggml-vulkan.so`
  to fail (undefined symbols, glslc skew), silently falling back to CPU. CPU bench CSV
  20260611-210750-llamacpp-vulkan.csv: backends=CPU, pp512@0=19.1 tok/s, tg128@0=3.2 tok/s.
  **Fixed 2026-06-12**: swapped to `docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv`
  (kyuz0's gfx1151 community build, GGML_BACKEND_DL=OFF, RADV auto-detected). See
  docs/troubleshooting.md for root cause and upstream issue #17414.
- **Bench 2026-06-12, ROCm vs Vulkan (open-questions #2 answer for this model)**:
  - ROCm tg128: depth 0 = 10.9 tok/s; depth 32768 = 8.3 tok/s.
    ROCm pp512: depth 0 = 295.7 tok/s; depth 32768 = 42.7 tok/s.
  - Vulkan tg128: depth 0 = 11.2 tok/s; depth 32768 = 10.1 tok/s.
    Vulkan pp512: depth 0 = 185.6 tok/s; depth 32768 = 113.2 tok/s.
  - **Verdict**: Vulkan wins on tg128 at every depth (+2% to +21%) and dominates pp512 at
    high context (depth 16384: +153%; depth 32768: +165%). ROCm wins only on pp512@depth0
    (+59%). For long-context workloads Vulkan is clearly superior.
  - **CAVEAT, numbers suspect**: both runs (2026-06-11 ~21:00-23:00) happened while
    the reference host was under interactive use. Clean unattended rerun scheduled 2026-06-13
    02:30 (`scripts/overnight-suite.sh`); treat the verdict as provisional until
    the rerun confirms it.

## Memory
~17GB weights + KV (grows with context), so MIN_FREE_GB=25.
