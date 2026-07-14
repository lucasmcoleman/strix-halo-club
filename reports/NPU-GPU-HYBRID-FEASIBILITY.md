# NPU+GPU Hybrid LLM Feasibility on Linux — Strix Halo Assessment
**Date:** 2026-06-21  
**Box:** Ryzen AI MAX+ 395 (Strix Halo), gfx1151 (RDNA3.5 iGPU / Radeon 8060S), XDNA2 NPU, 128GB unified  
**Current state:** FastFlowLM (NPU, ~19 tok/s for 4B) + llama.cpp/ROCm (GPU, ~57 tok/s for 27B) running **separately** — no hybrid.

---

## 1. How Windows Hybrid Works (the exact mechanism)

AMD's "hybrid" LLM execution is a **prefill-on-NPU / decode-on-iGPU split**, not a layer split or op-type split.

- **Prefill phase** (prompt processing, compute-bound): the entire context runs on the XDNA2 NPU, which delivers up to 50 TOPS. The NPU excels here because prefill is dominated by large matrix multiplications that map well to its fixed-function AI Engine tiles.
- **Decode phase** (token generation, memory-bandwidth-bound): the iGPU takes over. Token generation requires loading the full model's weight tensors from DRAM on every forward pass; the iGPU wins here because it has substantially wider DRAM bandwidth than the NPU's access path.

The rationale is that NPU reduces time-to-first-token (TTFT) — the user-perceptible wait before output begins — while the iGPU then delivers maximum sustained tokens-per-second (TPS). It is a **temporal** split (different hardware at different inference stages), not a **spatial** split (same token, different layers on different hardware).

### Published speedup numbers (AMD Ryzen AI 9 HX 370, DeepSeek-R1-Distill-Llama-8B INT4, Windows)

| Mode | TTFT (2048-tok ctx) | Decode TPS |
|---|---|---|
| Hybrid (NPU prefill + iGPU decode) | 5.01s | 17.6 tok/s |
| Hybrid (1024-tok ctx) | 2.68s | 19.2 tok/s |
| Hybrid (128-tok ctx) | 0.94s | 20.7 tok/s |

Reported prefill throughput implied: ~400 tokens/sec (the NPU handling 2048 tokens in ~5s).

AMD claims hybrid achieves **2.3× better TTFT** vs GPU-only, and **2.4× better decode TPS** vs NPU-only. The rationale: on a client-class iGPU, the NPU has more raw AI compute (50 TOPS of AIE) while the iGPU has more DRAM bandwidth for weight-streaming.

Note: on our Strix Halo MAX+ 395 box specifically, the GPU is unusually large (Radeon 8060S, ROCm/gfx1151) compared to the Ryzen AI 9 HX 370 used in AMD's published benchmarks. The 395 already hits 57 tok/s on the GPU alone for 27B models — its iGPU is far stronger than what AMD's hybrid spec targets, which changes the calculus (see Section 4).

### Software stack (Windows)

The complete Windows hybrid stack is:

1. **AMD Quark** (quantization — open source, Python, runs on Linux too) → produces an INT4 ONNX model
2. **`model-generate`** (postprocessing / partitioning — `pip install model-generate==1.7.1` from AMD's Windows-only PyPI) → applies the `hybrid_llm_npu.yaml` strategy (from the **Quark/ryzenai-onnx-utils** library, which *is* open source and **is installed on this box** at `~/quark-amd/`)
3. **`onnxruntime-genai-directml-ryzenai`** (OGA runtime wheel, Windows-only pip package) → the inference runtime that dispatches prefill to the NPU EP and decode to the DirectML/iGPU EP
4. **`onnx_custom_ops.dll`** (closed Windows binary, redistributed by AMD) → custom ONNX ops (MatMulNBits, FlatMLP, GQA, etc.) that OGA calls at runtime; this is what actually runs on the NPU and GPU; no Linux equivalent exists

The OGA "RyzenAI EP" (`RyzenAI` in genai_config.json provider_options) orchestrates the phase switching. The configuration key `hybrid_opt_token_backend: "npu"` controls whether decode runs on NPU (for NPU-only mode) or is omitted (for GPU decode in hybrid mode).

Local evidence of the model-preparation side: the full Quark partition strategy code lives at `~/quark-amd/quark/contrib/onnx_utils/src/ryzenai_onnx_utils/` and includes all `hybrid_llm_*.py` passes and `hybrid_llm_npu.yaml` strategy. This code runs the ONNX graph transformations (it's Python, cross-platform). What is missing on Linux is the **runtime** side — the OGA/RyzenAI EP binary and its custom ops.

---

## 2. Why It's Windows-Bound — The Exact Blockers

There are two distinct layers of blockage:

### Blocker A: The OGA / RyzenAI Execution Provider runtime (PRIMARY)

`onnxruntime-genai-directml-ryzenai` and `onnx_custom_ops.dll` are Windows-only closed binaries distributed by AMD. The RyzenAI EP dispatches ONNX graph nodes to either the NPU (via the amdxdna kernel driver + XRT + VitisAI runtime) or the iGPU (via DirectML, which is a Windows API). There is no Linux port of this EP, and there is no Linux port of DirectML. The `lemonade backends` output on this machine confirms this explicitly:

```
ryzenai-llm   npu   unsupported   Requires Windows
```

### Blocker B: DirectML for iGPU dispatch (SECONDARY)

The decode-phase dispatch to the iGPU uses DirectML — Microsoft's GPU acceleration API for Windows. DirectML has no Linux equivalent. On Linux, `amdgpu` + ROCm handles GPU compute, but OGA's RyzenAI EP is not wired to ROCm. Replacing DirectML with a ROCm backend inside OGA's RyzenAI EP would require AMD to build and ship a Linux EP, which they have not done as of 1.7.1.

### What IS on Linux from AMD

- `amdxdna` kernel driver: present and running (confirmed: `lsmod | grep xdna` → `amdxdna 172032 1`; `/dev/accel0` exists)
- FastFlowLM (FLM): the only Linux NPU LLM runtime; NPU-only, no GPU dispatch
- Quark's `ryzenai_onnx_utils` graph partition code: installed at `~/quark-amd/`, cross-platform Python, but it's model-prep only
- ROCm + llama.cpp / vLLM: iGPU fully working, but no NPU wiring

The amdxdna driver exposes the NPU to user space via `/dev/accel0`, and the XRT runtime handles job dispatch. In principle, a Linux hybrid runtime could be built on top of `amdxdna` + ROCm. AMD has not shipped one.

### Is the hybrid logic in open source OGA?

The upstream `onnxruntime-genai` repository (microsoft/onnxruntime-genai) is open source, but the RyzenAI EP and its custom ops library are AMD-proprietary extensions, distributed as precompiled Windows binaries. The graph partitioning transforms (Quark/ryzenai-onnx-utils) are open source; the runtime that executes the partitioned graph is not.

---

## 3. Linux Recreation Paths — Assessed

### Path A: Native AMD — wait for official Linux hybrid

**Current state:** As of Ryzen AI SW 1.7.1 (April 2026), the Linux page lists only: "CNN models in INT8/BF16, NLP encoder models, LLMs (NPU-only flow)". No hybrid. No OGA on Linux.

**Signs of movement:**
- AMD continues publishing Ryzen AI SW releases (1.3 → 1.4 → 1.5 → 1.6.1 → 1.7 → 1.7.1 in ~18 months), showing active development
- The `amdxdna` driver in mainline Linux is receiving regular updates (expandable heap in Linux 7.2, AIE4 support queued)
- GitHub issue #319 (user asking for Linux binaries) has not received an AMD response publicly, indicating no imminent announcement
- The OGA/RyzenAI EP would need DirectML replaced with ROCm — a substantial engineering effort; AMD has not signaled this publicly

**Verdict:** Not available now. No public roadmap commitment. The XDNA driver is converging with mainline kernel, which is necessary-but-not-sufficient — the closed runtime EP is the blocker. **Estimate: 12–24 months, uncertain, not guaranteed.**

### Path B: DIY hybrid using FLM (NPU) + llama.cpp/ROCm (GPU)

The community project [strix-halo-pipeline](https://github.com/mikealanni/strix-halo-pipeline) has already explored this. The key findings:

**What it does:** Runs a **small model on the NPU** (1.7B via FLM) and a **larger model on the GPU** (8B via llama.cpp/ROCm) in a sequential pipeline with overlapped warm-up:

1. FLM serves the prompt on the NPU (small model, fast TTFT ~700ms vs ~2s GPU-only)
2. While NPU streams tokens, llama.cpp pre-warms its KV cache for the GPU model asynchronously
3. GPU model then generates the final high-quality response

**Claimed performance (MAX+ 395):** ~700ms TTFT (vs ~2s GPU-only), ~25 tok/s final output.

**Is this "hybrid" in AMD's sense? No.** AMD's hybrid runs **one model** split across NPU (prefill) and GPU (decode), sharing a single KV cache. The strix-halo-pipeline runs **two different models** on two different accelerators sequentially. It gets better TTFT because the NPU's first-token latency is low, not because the NPU is doing the prefill for the GPU model. The GPU model still does its own prefill (assisted by the pre-warming).

**Why true AMD-style hybrid is not DIY-buildable today:**

True hybrid (AMD-style) requires:
1. A **single ONNX model** partitioned into NPU subgraph (prefill) + GPU subgraph (decode)
2. A **shared runtime** that owns both the KV cache and the dispatch logic
3. **FLM and llama.cpp share no KV cache** — they are completely separate runtimes with incompatible weight formats (FLM uses `.flm` AMD-proprietary format; llama.cpp uses GGUF). Activations and KV state cannot be passed between them.
4. Even if weights matched, NPU (FLM) runs weights in system RAM; GPU runs them in GTT/VRAM. Passing KV tensors between them would require copying across the memory hierarchy on every token step.

**Concrete effort estimate if you tried anyway:**
- You would need to implement a custom OGA-like runtime in C++/Python that: (a) calls into XRT/amdxdna for NPU inference, (b) calls into ROCm/HIP for GPU inference, (c) manages a unified KV cache in a format both can read. This is roughly the scope of writing a new inference runtime from scratch. Months of engineering at minimum, requiring deep expertise in both XRT and ROCm HIP. No existing open-source project does this.

**Verdict for DIY true hybrid:** BLOCKED for now — not on AMD's restriction, but on the fundamental incompatibility of FLM and llama.cpp as separate runtimes with no shared tensor primitives.

**Verdict for the strix-halo-pipeline approach:** FEASIBLE NOW, but it is a pipeline trick (draft-small-NPU + verify-large-GPU), not AMD-style hybrid. The speedup it delivers (better TTFT from NPU's fast first-token) is real but modest, and the "quality" of the final output is the GPU model's quality regardless.

### Path C: AMD TheRock / ROCm + XDNA convergence

AMD's [TheRock](https://github.com/ROCm/TheRock) project is building a unified ROCm build system. There is no evidence as of June 2026 that TheRock includes XDNA/NPU integration. ROCm targets the GPU compute stack (HIP, MIOpen, rocBLAS, etc.); XDNA targets the NPU via a completely separate driver/runtime path (amdxdna → XRT → VitisAI). These are architecturally separate compute subsystems. **No convergence path visible for LLM hybrid use.**

---

## 4. Summary Verdict

| Path | Status | What blocks it | Realistic timeline |
|---|---|---|---|
| AMD native Linux hybrid (OGA RyzenAI EP) | BLOCKED | Closed Windows binary (onnx_custom_ops.dll + DirectML-backed OGA EP); no Linux port announced | 12–24+ months, uncertain |
| DIY true hybrid (shared KV, single model, FLM+llama.cpp) | BLOCKED | FLM and llama.cpp are incompatible runtimes; no shared KV cache; would require writing a new inference runtime | Months of expert engineering, not off-the-shelf |
| strix-halo-pipeline style (NPU draft + GPU quality, sequential) | FEASIBLE NOW | No blockers; FLM serves NPU, llama.cpp serves GPU, orchestrated by Python | Hours to set up |
| Wait for AMD | UNCERTAIN | No public roadmap commitment for Linux hybrid | Unknown |

---

## 5. Recommendation for This Box

**Don't pursue hybrid as a priority goal.** Here's why:

The GPU on this box is an outlier. The Radeon 8060S (gfx1151, 128GB unified) already delivers **57 tok/s on a 27B model** (nex-n2-mini ROCmFP4), which is faster than AMD's published hybrid numbers on their primary benchmark hardware (the Ryzen AI 9 HX 370 does 17–21 tok/s in hybrid mode on an 8B model). AMD's hybrid was designed to rescue weaker iGPUs from slow decode; this GPU doesn't have that problem.

**What is worth doing:**

1. **NPU as a parallel offload lane** — the current architecture. `qwen3-it:4b` at 19 tok/s on the NPU while the GPU runs the main model. Zero GPU memory used, low heat. The NPU is genuinely useful here for lighter sub-tasks (see `hermes-npu-flm-report-2026-06-18.md`). This is live and working.

2. **strix-halo-pipeline style TTFT acceleration** — if TTFT matters for your use case (interactive chat UX), the NPU's ~700ms first-token vs GPU's ~2s is a real win for the *user's perception of responsiveness*. Worth evaluating if you have interactive user-facing workloads where TTFT is bottleneck. But for Hermes (agentic, async, non-interactive), this is secondary.

3. **Revisit OGA hybrid if AMD ships Linux support** — watch `ryzenai.docs.amd.com` release notes. The signal to act is: "Linux" appearing in the `ryzenai-llm npu: installed` row of `lemonade backends`. Until that row says `installed` instead of `Requires Windows`, the OGA path is moot.

**Bottom line:** AMD-style NPU+GPU hybrid (one model, NPU prefill, GPU decode) is Windows-only and will remain so for the foreseeable future. The only production-ready Linux approach is the strix-halo-pipeline draft trick (different models, sequential, FLM + llama.cpp). Given the GPU here already runs 57 tok/s — substantially faster than AMD's own hybrid numbers — the practical benefit of any hybrid approach on this box is marginal for throughput. The NPU's best role on this Linux box remains what it already is: a free, low-heat parallel lane for smaller models via FLM, while the GPU handles the main workload.

---

## Sources

- [AMD Ryzen AI 1.7.1 docs — OGA Flow](https://ryzenai.docs.amd.com/en/latest/hybrid_oga.html)
- [AMD Ryzen AI 1.7.1 docs — LLM Overview](https://ryzenai.docs.amd.com/en/latest/llm/overview.html)
- [AMD Ryzen AI 1.7.1 docs — Preparing OGA Models](https://ryzenai.docs.amd.com/en/latest/oga_model_prepare.html)
- [AMD Ryzen AI 1.7.1 docs — Linux Installation](https://ryzenai.docs.amd.com/en/latest/linux.html)
- [AMD Ryzen AI 1.7.1 Release Notes](https://ryzenai.docs.amd.com/en/latest/relnotes.html)
- [Hardware Corner: AMD Targets Faster Local LLMs](https://www.hardware-corner.net/amd-targets-faster-local-llms/) — HX 370 benchmark numbers
- [AMD Technical Article: Hybrid NPU/iGPU Optimized Agent](https://www.amd.com/en/developer/resources/technical-articles/2025/hybrid-npu-igpu-optimized-agent-on-amd-ryzen-ai-powered-pc-.html)
- [AMD Technical Article: RAG with Hybrid LLM](https://www.amd.com/en/developer/resources/technical-articles/2025/rag-with-hybrid-llm-on-amd-ryzen-ai-processors.html)
- [GitHub: strix-halo-pipeline (mikealanni)](https://github.com/mikealanni/strix-halo-pipeline)
- [FastFlowLM Linux docs](https://lemonade-server.ai/flm_npu_linux.html)
- [Phoronix: AMDXDNA expandable heap Linux 7.2](https://www.phoronix.com/news/AMDXDNA-Expandable-Heap)
- [GitHub: RyzenAI-SW issue #319 — Linux binaries request](https://github.com/amd/RyzenAI-SW/issues/319)
- Local: `~/quark-amd/quark/contrib/onnx_utils/src/ryzenai_onnx_utils/` — Quark/ryzenai-onnx-utils source (model-prep side)
- Local: `lemonade backends` output confirming `ryzenai-llm npu: Requires Windows`
