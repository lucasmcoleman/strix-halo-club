# The XDNA 2 NPU on Linux — what actually works

Honest findings from benchmarking NPU serving on this hardware (June 2026).
Short version: **use FastFlowLM (`flm`) directly. Skip the Lemonade wrapper on
Linux.** Nobody else seems to document this, so here is the evidence chain.

## The one working path

AMD's official NPU LLM stack (OGA / Ryzen AI, the 16K-context model collection,
Quark→`model-generate` custom builds) is **Windows-only** — `lemonade` itself
reports `ryzenai-llm npu: Requires Windows`. On Linux, the only thing that
executes LLMs on the XDNA 2 NPU is **[FastFlowLM](https://github.com/FastFlowLM/FastFlowLM)
(`flm`)**, a standalone runtime with its own quantized format (Q4NX) and an
OpenAI-compatible server:

```bash
flm pull qwen3-it:4b
flm serve qwen3-it:4b --port 8555 -c 8192   # OpenAI endpoint at /v1, API key "flm"
```

## Lemonade on Linux: tried, measured, not recommended

Lemonade (AMD's serving wrapper) fronts FLM on Linux. In real use it introduced
three independent failures that the underlying stack does not have
(`reports/hermes-npu-findings-2026-06-18.md`,
`reports/hermes-daily-driver-2026-06-18.md`):

1. **Tool-calling silently dropped.** With OpenAI `tools` supplied through
   Lemonade→FLM, gpt-oss-20b made 0/20 tool calls (the same weights score 75
   via a GPU backend). Retested via native `flm`: tool-calling works. A
   wrapper bug, not an NPU limit.
2. **Model pulls broken.** `lemonade` CLI loses its connection to the server
   mid-pull, and `lemonade load` re-pulls (and fails on) models already fully
   on disk. Native `flm pull` downloads the same models fine.
3. **`lemonade unload` leaks its llama.cpp backend.** An orphaned llama-server
   survived unload and OOM-cascaded an overnight bench run.

Bonus finding on the GPU side: for identical gpt-oss-20b weights, Lemonade's
GPU backend decoded ~40% slower than LM Studio (48 vs 68 tok/s). There is no
scenario measured here where the wrapper earned its layer.

## What the NPU is actually for

It will not beat the iGPU on speed — same gpt-oss-20b: **19.6 tok/s on NPU vs
67.8 on GPU**, TTFT 4.3s vs 0.8s. Its value is that it runs **beside** the GPU.
To be precise about memory: this is unified RAM, so NPU weights consume the
same physical pool as everything else — the point is they sit in ordinary
system RAM, taking **no GTT allocation and no GPU compute**, so the GPU's
budget and throughput stay untouched. Add low heat and decode that stays flat
as context grows (1k→4k barely moves it). That makes it a
**concurrent low-heat offload lane**: the GPU keeps the heavyweight agent
driver; the NPU takes light parallel tasks.

Full 9-model sweep via native `flm` (21 intelligence + 20 tool + 3 multi-turn
scenarios, graded): `reports/hermes-npu-flm-report-2026-06-18.md`. Headlines:

| Pick | Model | Why |
|------|-------|-----|
| Tool-calling offload | **qwen3-it:4b** | The only model both tool-capable (73/100) and fast (18.9 tok/s, TTFT 1.5s) |
| Bigger tool-capable | qwen3.5:9b | intel 74 / tool 70, but ~8 tok/s |
| Non-tool smart offload | gpt-oss:20b | best NPU intelligence (83), no tool calls |
| Avoid for agents | llama3.1, gemma3, phi4-mini, deepseek-r1 | 0 tool calls via FLM, middling intel |

**Tool-calling on FLM is Qwen-family-only.** Everyone else answers in prose —
FLM doesn't parse their tool templates. If you need a tool-calling NPU model,
it must be a Qwen.

## Custom models (fine-tunes) on the NPU

A pure-Linux pipeline — HF/safetensors → Q4_K_M GGUF → Q4NX → register with
`flm` — is confirmed end-to-end on this box (no Windows anywhere): a
Linux-converted Qwen3.5-4B ran on the NPU at 13.2 tok/s decode / 0.94s TTFT.
Runbook + scripts: [`npu-forge-workflow/`](../npu-forge-workflow/), using
[FLM_Q4NX_Converter](https://github.com/FastFlowLM/FLM_Q4NX_Converter) plus the
small fixes in `npu-forge-workflow/flm-q4nx-converter-fixes.patch` (notably a
skip-guard for qwen3.5-instruct MTP tensors the converter chokes on). Linux `flm`
has no `register` command; the workflow's `register_flm_model.py` edits
`model_list.json` directly (survives verification, re-run after FLM updates).

## Sharp edges

- **One execution slot.** Concurrent request storms against a single `flm`
  instance crashed it in testing
  (`reports/overnight-2026-06-22/PHASE2-coordinator.md`). One consumer per
  instance; a watchdog that health-checks HTTP (not just systemd state) is
  worth having (`reports/overnight-2026-06-22/watchdog.sh`).
- **NPU-as-draft for speculative decoding** looks tempting (idle silicon!) but
  a shared flm instance is exactly the concurrent-hammering case above — it
  needs a dedicated instance, and the verify-side economics didn't work out
  anyway (`reports/NPU-DRAFT-SPECDECODE.md`).
- The `-FLM`-suffixed model names in Lemonade route to FLM; anything else
  silently runs off-NPU. With native `flm` this ambiguity disappears.
- NPU–GPU *hybrid* execution of one model (AMD's Windows demo) has no Linux
  path today, and the GPU alone already beats AMD's published hybrid numbers
  on this class of model (`reports/NPU-GPU-HYBRID-FEASIBILITY.md`).
