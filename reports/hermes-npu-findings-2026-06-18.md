# NPU (Lemonade FastFlowLM) findings — 2026-06-18

> **⚠️ CORRECTION (later same day):** The two blockers below were **Lemonade-wrapper bugs, not NPU/FLM limitations.**
> Using the **native `flm` CLI** directly: `flm pull` downloads fine, and `flm serve` **does support tool-calling**
> (qwen3-it:4b made a proper structured `cron_create` call). So the NPU *is* viable for tool-calling agents.
> A corrected sweep via native `flm` (pull + serve, tools enabled) is running — see the forthcoming
> **`hermes-npu-flm-report-2026-06-18.md`**. Treat the "no tool-calling / broken pull" conclusions below as
> **specific to the Lemonade→FLM path**, which should be avoided in favor of native `flm`.

Supplementary investigation into using the **XDNA NPU** (via Lemonade's FastFlowLM / `flm` backend) as a
low-heat, GPU-memory-free offload for the Hermes agent. **Outcome: two hard blockers found; the broad sweep
is not feasible until they're resolved.** The investigation itself answers the core question.

## Verdict
The NPU is **not currently usable as a tool-calling agent backend**, and the model-download path is broken.
It remains a plausible **low-heat offload for non-tool text tasks** — but only once the pull issue is fixed.
Recommend treating NPU as a *future* supplementary lane, not something to wire into Hermes today.

## Findings

### 1. FastFlowLM does not support structured tool-calling — the decisive blocker
With tool definitions supplied (OpenAI `tools`), FLM **ignores them** and answers in prose. gpt-oss-20b-FLM
produced **0 tool calls across all 20 tool scenarios** on the NPU — the *same* model scored 75 on tool-calling
via LM Studio (GPU). Example: for "change the port in src/db.py", on GPU it called `read_file` first; on NPU it
just printed edited code as text. Tool-calling is *the* core agent capability, so this alone disqualifies the
NPU as Hermes' driver. (It would still work for non-tool sub-tasks: summarize/classify/extract/draft/reason.)

### 2. The FLM model-pull mechanism is broken — blocks breadth
Pulling any not-already-downloaded FLM model fails, two ways:
- `Error pulling model: Could not connect to Lemonade server (Failed to read connection)` — even though the
  server answers `curl` fine (the CLI's long pull op can't hold its connection to `lemond`).
- `FLM pull failed with exit code: 1` — fails partway through the weights (`model.q4nx`).
`lemonade load` also auto-pulls models it considers incomplete, so even models whose `model.q4nx` is already on
disk (Qwen3.5-9B 7.4G, Llama-3.1-8B 5.4G present) can't be loaded — the load triggers a failing re-pull.
Net: only **gpt-oss-20b-FLM** (fully downloaded earlier) is usable. Disk is fine (1.8TB free); this is a
Lemonade/FLM downloader or server-comms issue, not resources.

### 3. The one usable data point — gpt-oss-20b on NPU
| Metric | NPU (FLM) | GPU (LM Studio) |
|---|---|---|
| decode @1k / @4k | 19.6 / 18.9 tok/s | 67.8 / ~47 tok/s |
| TTFT @1k | 4.3s | 0.8s |
| intelligence | answered 18/21 (correct where emitted)* | 95 (graded) |
| tool-calling | **0/20 (unsupported)** | 75 |
| GPU memory used | 0 (runs on NPU, ~26GB system RAM) | ~14GB GTT |
| heat | low (NPU) | higher (GPU) |

\* With the harness fixed for FLM (native `decoding_speed_tps`/`prefill_duration_ttft`, `--ctx-size 8192`,
2048-token reasoning budget), intelligence capture works; 3 items still truncated by verbose reasoning.

**Takeaway:** the NPU is ~3.5× slower decode and ~5× slower TTFT than the GPU for the same model, but uses
**zero GPU memory** and runs cool — genuinely attractive for *concurrent low-heat offload*, just not for tools.

## Harness work completed (reusable when unblocked)
- `bench.py` now speaks FLM: reads native NPU metrics, captures `reasoning`/`reasoning_content`, `--intel-tokens`
  (NPU reasoners need ≥2048), and `--skip-tools` (since FLM has no function-calling).
- `npu-orchestrate.py` + `npu-matrix.json` ready to run the full roster the moment pulls work.

## Follow-ups to unblock (for a cool-hours session)
1. **Fix the FLM pull**: check Lemonade/FastFlowLM version + server logs, try `lemonade pull` directly with the
   server restarted, verify the FLM weights source/URL, consider a HF token. Re-pull the roster
   (qwen3.5-9b/4b, qwen3-8b, llama3.1-8b, deepseek-r1-8b, phi4-mini-4b, gemma3-4b).
2. **Recheck FLM tool-calling**: confirm whether a newer FastFlowLM build adds OpenAI tool-calling, or whether
   tool intents can be parsed from text via a chat template. If not, the NPU stays non-tool-only.
3. Then run the full NPU sweep (harness is ready) — framed as offload-model selection (intelligence + speed),
   not agent-driver selection.

*Usable NPU data: `bench-2026-06-18/raw/npu_gptoss20b.json`. Main GPU report: `hermes-daily-driver-2026-06-18.md`.*
