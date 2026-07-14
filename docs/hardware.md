# Strix Halo hardware notes

AMD Ryzen AI Max+ 395: 16 Zen 5 cores, Radeon 8060S iGPU (RDNA 3.5, **gfx1151**),
XDNA 2 NPU, 128GB LPDDR5X unified memory (this hardware: ~122GB usable).

## Unified memory: GTT vs VRAM
The iGPU has a small carve-out "VRAM" (BIOS-configurable) plus **GTT**: GPU access
to system RAM. A small VRAM number does NOT limit model size; GTT does. Check both:

    cat /sys/class/drm/card*/device/mem_info_gtt_total
    cat /sys/class/drm/card*/device/mem_info_vram_total

This hardware currently reports GTT 112GB / VRAM 1GB (doctor.sh prints both).

## Kernel parameters (community baseline: kyuz0 toolboxes)
    amd_iommu=off amdgpu.gttsize=126976
- `amdgpu.gttsize` (MiB) raises the GTT ceiling (~124GB here).
- `amd_iommu=off` is reported to help perf. Both are INHERITED community advice;
  A/B test on this hardware (open-questions #6). `scripts/doctor.sh` reports current state.

## Devices and permissions
- ROCm/HIP needs `/dev/kfd` + `/dev/dri/renderD128`; Vulkan needs only `/dev/dri`.
- The NPU is `/dev/accel/accel0` (amdxdna driver).
- Containers need `group_add` with the HOST's render/video GIDs (this host: 993/44;
  do not copy GIDs between machines; `getent group render video`).

## Memory budget by recipe (validated numbers, ~112GB GTT pool)

| Recipe | Quant | Weights | KV (at ctx) | Total est. | Fits alone? |
|---|---|---|---|---|---|
| step3.7-flash (198B MoE VLM) | UD-Q3_K_XL | 89GB + 3.7 MTP + 4 mmproj | ~6.5GB q8_0 @256K (hybrid attn) | ~107GB | yes, nothing else |
| minimax-m2.7-reap (139B MoE) | i1-Q4_K_M | 84GB | ~16GB q8_0 @128K (full-attn GQA) | ~104GB | yes, nothing else |
| gpt-oss-120b | MXFP4 | ~60GB | grows with ctx | ~65GB+ | yes |
| deepseek-v4-flash (ds4) | n/a | ~84GB | n/a | ~90GB | yes |
| qwen3.6-27b | Q4_K_M | ~17GB | grows with ctx | ~25GB @32K | yes, room to spare |
| qwen3.6-35b-a3b (MoE) | MXFP4_MOE | ~21GB | grows with ctx | ~30GB | yes |
| nex-n2-mini (27B-class MoE) | ROCmFP4 | ~21GB | 10.7GB f16 @128K | ~30GB | yes |
| qwen3.5-4b | Q4_K_M | 2.8GB | small | ~9GB | yes (pairs well) |
| qwen3-tts (1.7B) | n/a | ~6GB VRAM | n/a | ~6GB | coexists with a mid-size LLM |
| llama3.2-3b-flm (NPU) | Q4NX | ~3GB system RAM | modest | 0 GPU | runs BESIDE any GPU model |

Sources: each recipe README's Memory section. Rule: one big model at a time;
launch/verify warn when free memory looks too low (MIN_FREE_GB per recipe).

## Kernel version
Community reports gfx1151 stability issues on older kernels (kyuz0: avoid < 6.18.4).
This hardware runs 7.0.x, which is fine. Re-run doctor.sh after kernel upgrades.
