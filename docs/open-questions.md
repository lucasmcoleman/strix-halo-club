# Open questions: inherited settings awaiting A/B data

The baseline-skepticism worklist. Each entry: hypothesis, test, then move the
verdict into the relevant doc/recipe and check it off.

1. **HSA_OVERRIDE_GFX_VERSION=11.5.1 still needed?** Current ROCm 7.2 images may
   know gfx1151 natively. Test: qwen3.6-27b/llamacpp-rocm verify+bench with the
   env var removed.
   **RESOLVED 2026-06-11**: NOT required; full-rocm image (build ac4cddeb0) recognises
   gfx1151 natively without the spoof. Both arms ran on ROCm/GPU. Arm A (with):
   pp512=292.1 tok/s, tg128=11.7 tok/s; Arm B (without): pp512=286.2 tok/s,
   tg128=11.0 tok/s (tg stddev 0.68 vs 0.05). Delta is small (~2% pp, ~6% tg) but
   Arm B showed higher variance, so the var is KEPT in rocm.yml as a harmless stabiliser
   with an updated comment. vllm/base.yml untouched (untested there).
2. **ROCm vs Vulkan per model.** llm-tracker says Vulkan often wins. Test:
   bench.sh both variants of qwen3.6-27b; repeat per new model.
   **qwen3.6-27b verdict (2026-06-12)**: Vulkan wins on tg128 at all depths (+2%–+21%)
   and dominates pp512 at high context (depth 32768: Vulkan 113 vs ROCm 43 tok/s, +165%).
   ROCm only leads on pp512@depth0 (296 vs 186, +59%). Use Vulkan for long-context.
3. **KV cache q8_0 vs f16.** Speed/memory vs quality at 262K ctx. Test: bench both;
   spot-check long-context recall.
   **Speed data 2026-07-14** (landed 2026-07-28): qwen3.6-27b/llamacpp-rocm with
   `-ctk q8_0 -ctv q8_0` (BENCH_TAG=kvq8) measures pp512 278.7 tok/s and tg128
   11.40 at depth 0, against the f16 baseline's 292.1/11.7 (OQ#1 arm A): about
   -5% pp and -2.5% tg, i.e. near speed parity for roughly half the KV memory.
   Data: `models/qwen3.6-27b/results/20260714-130219-llamacpp-rocm-kvq8.csv`.
   Long-context quality spot-check still not done, so the entry stays open.
4. **vLLM conservative flags.** gpu-memory-utilization 0.65 (why not 0.85+ on
   unified memory?), max-model-len=4096, enforce-eager. Test: raise each
   individually on qwen3.5-27b-awq, watch stability + tok/s.
   **Measured 2026-07-14** (landed 2026-07-28): the vllm-tuned variant (all
   three flags changed at once) probes 2.93/3.07/3.06 tok/s against the
   baseline's 4.98/5.85/5.64 on the identical bench.sh probe: about 45%
   SLOWER. torch.compile + PIECEWISE CUDA graph capture do work on gfx1151,
   at ~13 min startup. Promotion is not warranted on this data; if pursued
   further, bisect the three flags individually per the original test plan.
   Data: `models/qwen3.5-27b-awq/results/20260714-135435-vllm-tuned-tuned.csv`.
5. **group_add GIDs needed at all for root containers?** Production ran with wrong
   GIDs (109/108) and worked. Test: drop group_add from one recipe, observe.
6. **Kernel cmdline: amd_iommu=off, amdgpu.gttsize.** Community advice, untested
   here. Test: bench before/after toggling (requires reboots; batch it).
7. **MTP speculative decoding on Vulkan.** Does --spec-type draft-mtp work/help
   on the Vulkan backend? Test: qwen3.6-27b/llamacpp-vulkan with and without.
   **Verdict (2026-06-12)**: MTP (`--spec-type draft-mtp --spec-draft-n-max 3`) works
   correctly on Vulkan with the kyuz0 image. No startup errors, verify passed cleanly.
   Speed benefit vs. no-MTP not A/B tested on Vulkan (bench.sh uses llama-bench which
   doesn't exercise MTP paths).
8. **LLAMA_HIP_UMA / unified-memory env flags.** Ollama config carries
   LLAMA_HIP_UMA=1; upstream llama.cpp images may not honor it. Test: document
   actual allocation behavior (GTT vs VRAM) per backend.
9. **Working Vulkan container source.** Upstream llama.cpp Vulkan images are
   broken (see troubleshooting). Candidates: wait for upstream fix; kyuz0
   amd-strix-halo-toolboxes images; build locally from llama.cpp source with
   bundled shaders. Test: swap image in engines/llamacpp/vulkan.yml, re-verify;
   verify.sh now catches CPU fallback. Blocks #2 and #7.
   **RESOLVED (2026-06-12)**: `docker.io/kyuz0/amd-strix-halo-toolboxes:vulkan-radv`
   works. Root cause: upstream `GGML_BACKEND_DL=ON` + glslc skew (upstream issue #17414).
   kyuz0 build uses `GGML_BACKEND_DL=OFF`, RADV gfx1151 confirmed in llama-bench GPU info.
   engines/llamacpp/vulkan.yml updated; unblocks #2 (answered) and #7 (answered).
10. **Should `--fit off` + `--no-mmap` be default for all llamacpp recipes?**
    Found 2026-06-12 on gpt-oss-120b (60GB MoE): default `--fit on` hung >60 min
    in "fitting params to device memory" (one core spinning, no progress), and the
    mmap load path degenerated to ~30MB/s small random reads. With `--fit off` +
    `--no-mmap` the (page-cache-warm) load completed in 30s. qwen3.6-27b (17GB)
    loads fine with defaults, so this may be size- or MoE-dependent. Test: A/B
    cold-load time per recipe with each flag independently; if --no-mmap wins
    broadly, move both into the engine base instead of per-recipe overlays.
11. **Lemonade wrapper bugs on Linux: fixed upstream?** Found 2026-06-18: broken
    model pulls, tool-calling not passed through to FLM, `lemonade unload` leaking
    its llama.cpp backend (see docs/npu.md). All reproduced on Lemonade 10.2.0 +
    FLM 0.9.41. Test: retry all three on each new Lemonade release; if fixed,
    soften the "not recommended" verdict in docs/npu.md and engines/lemonade/.
12. **Linux `flm register` command.** Custom Q4NX models need a manual
    model_list.json edit (npu-forge-workflow/register_flm_model.py). Watch
    FastFlowLM releases for a native register/import CLI; switch the workflow
    when it lands.
13. **Remote-draft speculative decoding: revisit when llama.cpp #15189 merges.**
    The CPU-draft + vLLM-verifier coordinator works (84% acceptance, provably
    coherent) but nets 0.51× because `prompt_logprobs` disables vLLM's prefix
    cache (reports/overnight-2026-06-22/PHASE2-coordinator.md). A cached
    echo+logprobs verifier (llama.cpp PR #15189) would likely flip it to a real
    speedup. Test: re-run the coordinator against llama-server once merged.
17. **fable-fusion-711: is the MTP quant actually faster than the stock quant?**
    UNRESOLVED. An interleaved 4-cycle run on 2026-07-27 gave MTP 7.05 tok/s
    against stock 5.99, but the paired t-test on per-cycle differences is
    t(3) = 1.92 against a critical 3.182, 95% CI (-0.71, +2.85) including zero,
    sign test 3 of 4 at p = 0.625. The MTP arm is itself unstable (cv 13.5%,
    range 6.22 to 8.10). What IS established: draft acceptance 90.8 to 91.8%,
    and a footprint difference of 56 to 58GB against 33 to 34GB at -c 131072.
    Test: `scripts/ab.sh` with 8 or more cycles, or reduce per-run noise first.
    The recipe currently serves the MTP quant on the strength of acceptance and
    the unresolved-but-positive mean, not on a demonstrated speed win.
    **RESOLVED 2026-07-27**: 8 interleaved cycles gave mean diff +0.222 with
    95% CI (-0.519, +0.963), t(7) = 0.710, sign test 5/8 at p = 0.727. Both
    arms are unstable (cv 13.9% and 25.6%), and resolving the observed
    difference at this noise level needs about 90 cycles. Verdict: the two
    quants are speed-indistinguishable under realistic conditions, and the
    choice between them is footprint versus the possibility of a small MTP
    gain. Both files are retained. Data:
    `models/fable-fusion-711/results/20260727-210641-ab-serve-vs-stock-recovered.csv`.
    2026-07-27, later: on the strength of this verdict the MTP file was
    removed on footprint grounds (56 to 58GB against 33 to 34GB resident) and
    the recipe now serves the stock Q6_K; "both files are retained" above
    describes the state at resolution time only.
14. **fable-fusion-711: is `--spec-draft-n-max 3` better than the deployed 2?**
    The recipe ships n=2, the value DavidAU's model card states its acceptance
    guidance against and the only value measured cleanly. An n=3 arm run on
    2026-07-26 (on the since-replaced Q8_0 quant) was contaminated by 8 upstream
    requests, so its 6.20/6.69/7.51 spread is unusable, though its best run hints
    at parity or better. The sibling qwen3.6-27b recipe uses 3. Test: n=2 against
    n=3 on Q6_K, INTERLEAVED with a thermal cooldown per arm (see OQ#16), 4
    cycles, interference count 0.
    **MOOT 2026-07-27**: the MTP quant was removed after OQ#17; there is no
    draft head to tune. Revisit only if an MTP variant returns.
16. **Thermal drift invalidates sequential A/B on this host.** Found 2026-07-27
    while comparing the fable-fusion-711 MTP and stock quants. Running all of one
    arm then all of the other reported 6.21 against 6.00 ("within noise"); the
    same pair interleaved with a cooldown to 70C before each server start
    reported 7.05 against 5.99, with MTP leading in 3 of 4 paired cycles. Tctl
    was 89C at the first arm's start and 96.8C by the second, and one run showed
    pp of 27 tok/s against 84 on its siblings. Any A/B on this host that compares
    arms measured minutes apart under sustained load is suspect. Test/practice:
    interleave arms one run at a time, alternate which arm leads each cycle, cool
    to a fixed floor before every server start, and report per-cycle pairs rather
    than only the means.
15. **laguna-s21: is the 256K lane usable, and what does it cost?**
    The recipe serves the vendor's validated 131072 safe lane. The model
    advertises 262144, but the runtime marks that lane experimental: it has not
    passed the vendor's full-depth prefill, multi-turn, and cache-replay gates,
    and the first runtime release could lose the Vulkan device during deep Flash
    Attention prefill on RADV. Test: `STABILITY_MODE=performance` with a
    full-depth 256K prefill, watching for DeviceLost and measuring the tok/s and
    KV cost against the 29.4 tok/s measured at 128K.
