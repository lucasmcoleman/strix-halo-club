# llama.cpp on gfx1151: kernel-sprint findings (2026-07-12)

Radeon 8060S / gfx1151 (Strix Halo, RDNA3.5), unified LPDDR5-8000, ROCm 7.11 SDK (TheRock wheels),
upstream llama.cpp master f40a2e5f1. Single-user latency focus (batch-1 tg first, pp second).

**TL;DR:** No free ≥10% kernel win is sitting on the floor for batch-1 decode — it's already at the
memory bandwidth roofline. Prompt processing is compute-healthy. The one obvious lever (HIP graphs)
does nothing here. Two real leads remain (glm4-family pp; q4_K small-batch). And beware: co-resident
inference makes single-shot benchmarks lie.

## 1. Building on this box (save yourself the afternoon I lost)
The system `/opt/rocm-7.2.2` ships the compiler but **not** the HIP dev CMake package (no
`hip-config.cmake` / `hip-lang` / `hipconfig` / `hipcc`), so a plain `-DGGML_HIP=ON` configure fails
with "Failed to find HIP root directory". The build that actually works uses the **TheRock ROCm SDK
pip wheels** (`_rocm_sdk_devel`, ROCm 7.11 nightly, with a gfx1151-tuned rocBLAS in
`_rocm_sdk_libraries_gfx1151`). Minimal working configure:

```bash
DEVEL=<venv>/site-packages/_rocm_sdk_devel
export ROCM_PATH=$DEVEL HIP_PATH=$DEVEL HIP_PLATFORM=amd PATH="$DEVEL/bin:$PATH"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1151 -DGPU_TARGETS=gfx1151 -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER=$DEVEL/lib/llvm/bin/amdclang++ -DCMAKE_PREFIX_PATH=$DEVEL \
  -DCMAKE_HIP_FLAGS="--rocm-device-lib-path=$DEVEL/lib/llvm/amdgcn/bitcode -I$DEVEL/include"
```

## 2. HIP graphs (`GGML_HIP_GRAPHS`) do NOT help — verified
Batch-1 decode issues ~400 kernel launches/token, so graph capture "should" help. It doesn't.
An **interleaved** A/B (two prebuilt binaries, ON/OFF alternated within one lock hold so both see the
same background load) on glm4-9B Q4_K: pp512 OFF 229 vs ON 225, tg128 both ~29.0 — indistinguishable.
Other models agree (≤1%). Correctness is bit-identical (perplexity `[40]9.3931` ON==OFF; greedy gen
identical). **Recommendation: leave it off; don't chase it.** (A naive single-shot A/B *looked* like
+43% pp — that was pure contention drift. Don't trust single-shot numbers on this box.)

`GGML_HIP_MMQ_MFMA` is likewise a no-op on gfx1151 (MFMA is CDNA-only; `amd_mfma_available()` is false
on RDNA3.5).

## 3. Where the time actually goes
- **Batch-1 tg is memory-bandwidth-bound.** Measured effective BW: 3B Q8_0 ≈163 GB/s, glm4-9B Q4_K
  ≈178 GB/s. Theoretical 256 GB/s; achievable (STREAM-class) ≈210–230 GB/s → we're at ~72–85% of
  achievable. The mmvq matvec kernels are near the roofline; a ≥10% tg win would need to beat memory
  bandwidth. Lever that works: smaller weights (Q4_K/MXFP4 already do this), not kernels.
  - Corollary: quantized matrices ≤~32 MB partially fit the MALL cache, so microbenchmarks
    (test-backend-ops) overstate matvec BW (q4_K n=1 shows ~235 GB/s cached vs ~178 real).
- **pp is compute-healthy:** MUL_MAT ~9.3 TFLOPS at n=512 for q8_0/q4_K/mxfp4 — near the RDNA3.5
  dot-product peak. Flash-attn at batch-1 is memory-bound (reading KV), not a defect.

## 4. Two leads worth a dedicated session (need rocprofv3 — not installed here)
- **glm4 / GLM-4.x pp is ~2.6x slower than qwen3** at the same quant & size (interleaved, matched:
  glm4-9B ~190 t/s vs qwen3-8B ~495 t/s pp512). Structurally-standard graph; suspects are the high
  GQA (16:1) attention path and/or the many-small-op sync pattern. High value given GLM-4.5-Air /
  GLM-4.6 popularity. Localize with per-op profiling before touching kernels.
- **q4_K small-batch (n=2..8) mmq** underperforms (1.70 TF at n=8 vs mxfp4 4.15 / q8_0 2.67). Matters
  for speculative decode / small-batch serving. A K-quant MMQ tile/occupancy tuning target.

## 5. Benchmarking hygiene on a shared Strix Halo box
A co-resident llama-server serving other workloads swung glm4 pp by ~48% (162↔241 t/s) between load
conditions — dwarfing any sub-10% kernel change. **Use interleaved A/B with prebuilt binaries under a
GPU lock; distrust single-shot before/after.** Ideally quiesce other GPU users first.
</content>
