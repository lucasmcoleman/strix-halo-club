# Troubleshooting

**Start every session with `./scripts/doctor.sh`.**

## Known breakage (real scars, this box)

### MIOpen 3.3.0 × gfx1151 — WhisperX GPU blocked
PyTorch/MIOpen convolution kernels missing for gfx1151 ISA. WhisperX and
insanely-fast-whisper GPU modes crash. Workaround: CPU mode (conv-free
transformer inference — llama.cpp, vLLM — is unaffected).

### ROCm image/host version mismatch
A container built against ROCm 7.0 segfaults on the 7.2 host stack (seen with
insanely-fast-whisper). Rule: rebuild GPU images when the host ROCm major.minor
changes; suspect mismatch on any post-upgrade segfault.

### Unified-memory OOM collisions
Two large models loading simultaneously = OOM with no warning. Production lesson
(2026-06-06): make llama-swap groups exclusive. In this repo, launch.sh's
MIN_FREE_GB warning is the guard — heed it.

### Wrong group_add GIDs
GIDs differ per host (here: render=993, video=44; an old config carried 109/108).
Symptom: device permission errors in non-root containers. Fix: .env GIDs;
doctor.sh validates them.

### System /opt/rocm is a phantom install
Host-level ROCm here is incomplete; engines bring their own (containers) or use
venv wheels (ds4 via TheRock). Never link host builds against /opt/rocm.

### Upstream Vulkan docker images broken (2026-06-11) — RESOLVED 2026-06-12
`ghcr.io/ggml-org/llama.cpp:server-vulkan` and `:full-vulkan` fail to load
`libggml-vulkan.so` (undefined symbol `matmul_id_subgroup_q6_k_f32_dot2_aligned_
f16acc_data`) and silently fall back to CPU. Root cause: upstream builds with
`GGML_BACKEND_DL=ON` (dynamic loading) but the Vulkan shader glsl compiler (glslc)
version skew means the companion shader blob is absent from the image. Upstream issue
#17414. Host RADV + gfx1151 is fine (vulkaninfo confirms).

**Resolution**: swap `engines/llamacpp/vulkan.yml` to use
`docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv` — kyuz0's gfx1151 community
build of llama.cpp master, built without `GGML_BACKEND_DL`, binaries at `/usr/bin/`,
RADV auto-detected via `/dev/dri`. No `LD_LIBRARY_PATH` needed.
verify.sh + bench.sh confirmed working on Vulkan backend 2026-06-12 (open-questions #9
RESOLVED). Entrypoints: `/usr/bin/llama-server`, `/usr/bin/llama-bench`.

## Failure protocol
1. doctor.sh
2. compose logs / .run/<model>-<variant>.log
3. Fixed? Record the cause in the recipe README "Quirks" section.
   Not fixed? Add it here with the evidence.
