# NPU-Forge Workflow: Custom Models on AMD XDNA NPU

**CONFIRMED pure-Linux, end-to-end, 2026-06-21**:
Generate GGUF → Q4NX-convert → register → serve, all on the Strix Halo box
itself. No Windows or Wine involved. A Linux-built Qwen3.5-4B actually ran on
the NPU under this path (decode 13.2 t/s, prefill 42.8 t/s, TTFT 0.94s).

The Windows export path (`WINDOWS_EXPORT.md`) is kept as an **optional
fallback** — useful if you don't want to set up `FLM_Q4NX_Converter`'s venv
locally, or if you're starting from a Windows-only toolchain — but it is not
the recommended or primary path.

---

## Overview

The AMD XDNA NPU requires models in `.q4nx` format, produced by
[`FLM_Q4NX_Converter`](https://github.com/FastFlowLM/FLM_Q4NX_Converter)
(apply `flm-q4nx-converter-fixes.patch` from this directory after cloning —
it adds a skip-guard for qwen3.5-instruct MTP/nextn tensors the converter
otherwise crashes on, and neutralizes a debug `sys.argv` override in
`convert.py`). The converter is pure Python (PyTorch + numpy + gguf)
with no OS-specific code, so it runs on Linux exactly as well as Windows. The
confirmed pure-Linux workflow:

1. Converts your model (HF repo, local safetensors, Foundry merge) to Q4_K_M GGUF on Linux (`generate_npu_gguf.sh`).
2. Converts the GGUF to `.q4nx` **on the same Linux box**, via `FLM_Q4NX_Converter`'s
   `create_converter()` Python API (`convert_q4nx.py`), the same API this workflow's
   scripts have always used and tested. The repo's `convert.py` CLI is also usable
   at HEAD (its `sys.argv`-clobbering bug was fixed in commit `0d0c232`,
   2026-06-09), but this workflow standardizes on the programmatic API.
3. Registers the `.q4nx` directory with `flm` on Linux (`register_flm_model.py`,
   editing `model_list.json` + placing files in `~/.config/flm/models/`) and serves it.

All conversion steps are CPU/disk only — no GPU required in any stage. The
Windows round-trip (steps 2 replaced by a Windows machine, files shipped back
via `scp`) remains available in `WINDOWS_EXPORT.md` as a fallback.

---

## Files in this directory

| File | Purpose |
|------|---------|
| `generate_npu_gguf.sh` | Linux: model → Q4_K_M GGUF + manifest |
| `register_flm_model.py` | Linux: add custom model to flm's model_list.json |
| `convert_q4nx.py` | Windows: drop into FLM_Q4NX_Converter repo, converts GGUF → Q4NX |
| `finetune_then_generate.sh` | Optional: Foundry fine-tune → merge → calls generate_npu_gguf.sh |
| `WINDOWS_EXPORT.md` | Full Windows export runbook with PowerShell snippets |
| `README.md` | This file |

---

## Quick reference

```
Linux                                    Windows
─────────────────────────────────        ──────────────────────────────────
./generate_npu_gguf.sh \                 # In FLM_Q4NX_Converter root:
  Qwen/Qwen2.5-7B-Instruct \            python convert_q4nx.py \
  my-qwen-7b                              my-qwen-7b.Q4_K_M.gguf \
                                          my-qwen-7b-NPU2
          │                                       │
          ▼                                       ▼
  my-qwen-7b.Q4_K_M.gguf ──scp──►    my-qwen-7b-NPU2/
  my-qwen-7b.manifest.json              model.q4nx
                                        config.json
                                        tokenizer.json
                                        tokenizer_config.json
                                               │
                              ◄──scp───────────┘
                                               │
                                               ▼
                              ~/.config/flm/models/my-qwen-7b-NPU2/
                              sudo python3 register_flm_model.py ...
                              flm run my-qwen-7b-npu2:default
```

---

## Worked Example: Qwen2.5-0.5B

This is the actual test model used to validate the Linux half of this workflow.

### Step 1 — Linux: Generate Q4_K_M GGUF

```bash
cd npu-forge-workflow   # from the repo root

./generate_npu_gguf.sh \
  "Qwen/Qwen2.5-0.5B" \
  "qwen25-0.5b-test" \
  "2026-06-21T00:00:00Z"
```

Output:
```
/tmp/npu-forge-work/qwen25-0.5b-test/qwen25-0.5b-test.f16.gguf   (intermediate)
./qwen25-0.5b-test.Q4_K_M.gguf
./qwen25-0.5b-test.manifest.json
```

The script prints the exact `scp` command and Windows command at the end.

### Step 2 — Linux → Windows: Copy the GGUF

```bash
# From your Linux box:
scp ./qwen25-0.5b-test.Q4_K_M.gguf \
    YourUser@windows-pc:"C:/Users/YourUser/npu-forge/"

# Also copy the helper script:
scp npu-forge-workflow/convert_q4nx.py \
    YourUser@windows-pc:"C:/Users/YourUser/npu-forge/FLM_Q4NX_Converter/"
```

### Step 3 — Windows: Convert to Q4NX

```powershell
cd C:\Users\YourUser\npu-forge\FLM_Q4NX_Converter
.\venv\Scripts\activate

python convert_q4nx.py `
  "C:\Users\YourUser\npu-forge\qwen25-0.5b-test.Q4_K_M.gguf" `
  "qwen25-0.5b-test-NPU2"
```

Takes ~5 seconds for 0.5B, ~24 seconds for 7B.

### Step 4 — Windows → Linux: Copy the NPU2 directory back

```powershell
# From Windows PowerShell:
scp -r "C:\Users\YourUser\npu-forge\FLM_Q4NX_Converter\qwen25-0.5b-test-NPU2" `
       "youruser@your-strix-halo-host:~/.config/flm/models/"
```

Or from Linux:

```bash
scp -r YourUser@windows-pc:"C:/Users/YourUser/npu-forge/FLM_Q4NX_Converter/qwen25-0.5b-test-NPU2" \
    ~/.config/flm/models/
```

### Step 5 — Linux: Register with flm

```bash
sudo python3 npu-forge-workflow/register_flm_model.py \
  qwen25-0.5b-test-npu2 \
  ~/.config/flm/models/qwen25-0.5b-test-NPU2 \
  --family qwen2 \
  --param-size 0.5B \
  --ctx 4096 \
  --max-prefill 2048

# Verify:
flm list
```

### Step 6 — Run on NPU

```bash
# Interactive chat:
flm run qwen25-0.5b-test-npu2:default

# OpenAI-compatible API (pick a port no other flm instance is using):
flm serve qwen25-0.5b-test-npu2:default --port 52626

# Quick bench:
flm bench qwen25-0.5b-test-npu2:default
```

---

## Using with a Foundry fine-tune

If you have fine-tuned a model with Foundry (LoRA merge already done):

```bash
# Dry-run to see the full command sequence:
./finetune_then_generate.sh \
  --base-model "Qwen/Qwen2.5-7B-Instruct" \
  --dataset "./data/my_training.jsonl" \
  --name "my-qwen-7b-ft" \
  --dry-run

# Actually run (takes ~30min for 7B):
./finetune_then_generate.sh \
  --base-model "Qwen/Qwen2.5-7B-Instruct" \
  --dataset "./data/my_training.jsonl" \
  --name "my-qwen-7b-ft" \
  --execute

# If you already have a merged_model dir from a previous Foundry run:
./finetune_then_generate.sh \
  --base-model "Qwen/Qwen2.5-7B-Instruct" \
  --dataset "ignored" \
  --output-dir "/server/ai/models/my-ft-run" \
  --name "my-qwen-7b-ft" \
  --skip-train \
  --execute
```

Foundry merged output is at `{output_dir}/merged_model/` — pass that directory
directly to `generate_npu_gguf.sh` if you want to skip the wrapper:

```bash
OUTPUT_DIR=./output ./generate_npu_gguf.sh \
  /server/ai/models/my-ft-run/merged_model \
  my-qwen-7b-ft
```

---

## Supported architectures

The converter has configs for: `llama`, `qwen2`, `qwen3`, `qwen3.5` (0.8B/2B/4B/9B),
`gemma3`, `gemma4`, `phi4`, `gpt-oss`, `lfm2`, `nanbeige`.

FLM runtime dispatches via `model_type` in config.json to `.so` files in
`/opt/fastflowlm/lib/flm/`. If your fine-tune's base model config has
`"model_type": "llama"`, FLM will load `libllama_npu.so` automatically.

Check what's available:
```bash
ls /opt/fastflowlm/lib/flm/lib*_npu.so
ls /path/to/FLM_Q4NX_Converter/configs/
```

---

## Linux flm registration: confirmed working

The `flm` binary on Linux has no `register` command (only: `run`, `serve`, `pull`,
`remove`, `check`, `list`, `bench`, `validate`, `port`, `help`). The workaround
— editing `/opt/fastflowlm/share/flm/model_list.json` + placing files in
`~/.config/flm/models/` — is **confirmed working end-to-end (2026-06-21)**: a
Linux-built Qwen3.5-4B was registered this way, appeared in `flm list`, and ran
on the NPU (decode 13.2 t/s, prefill 42.8 t/s, TTFT 0.94s). Watch for the
arch-specific `addr_*` config fields and xclbin-symlink gotchas noted below.

**Test protocol:** after registration, run `flm list` and verify your model appears,
then `flm bench` it before `flm run`. If it crashes or produces garbage, check the
troubleshooting section. The most likely failure is wrong `family` (wrong `.so`
dispatch) — reconvert with explicit `--family` if autodetect went wrong.

If `model_list.json` edit doesn't work, two fallbacks exist:
- `FLM_MODEL_PATH` env var (referenced in community docs, may override the path)
- `FLM_CONFIG_PATH` env var (seen in binary strings)

---

## Hard-won gotchas (from the confirmed 2026-06-21 Linux run)

- **`config.json` / `tokenizer_config.json` are NOT emitted by the converter**
  — copy them from the HF base model into the output dir.
- **The `addr_*` fields** (`addr_qk`, `addr_kv`, `addr_l_begin_mha`, ...) in
  `config.json` encode the NPU SRAM KV-cache layout. They are arch- AND
  size-specific and the converter does not generate them. Wrong values →
  crash or garbage on the NPU. Copy them from an already-installed same-arch,
  same-size catalog model's `config.json` (e.g. for a qwen3.5-4B fine-tune,
  from `~/.config/flm/models/Qwen3.5-4B-NPU2/config.json`).
- **Strip vision fields** from qwen3.5 base configs
  (`vision_model_weight`, `vision_config`) for text-only builds — flm errors
  on references to absent weights.
- **xclbin symlink**: flm looks for NPU kernels at
  `/opt/fastflowlm/share/flm/xclbins/<model-dir-name>/` — symlink it to a
  same-arch installed model's xclbins dir.
- **`flm_min_version` must match your installed flm** — a mismatched value
  makes FLM silently auto-delete the model dir (`register_flm_model.py`
  handles this).
- **MTP/nextn tensors** in qwen3.5-instruct GGUFs crash the stock converter —
  covered by `flm-q4nx-converter-fixes.patch` (dropping them is correct; flm
  doesn't use them).

## Environment variables for generate_npu_gguf.sh

| Variable | Default | Description |
|----------|---------|-------------|
| `LLAMA_CPP_DIR` | auto-detected | Path to llama.cpp checkout |
| `LLAMA_QUANTIZE` | auto-detected | Path to `llama-quantize` binary |
| `PYTHON_BIN` | auto-detected | Python with `transformers` (for convert_hf_to_gguf.py) |
| `HF_DOWNLOAD_PYTHON` | auto-detected | Python with `huggingface_hub` (for HF repo download) |
| `WORK_DIR` | `/tmp/npu-forge-work/<name>` | Scratch dir for intermediate f16 GGUF |
| `OUTPUT_DIR` | current dir | Where to write final GGUF + manifest |
| `ARCH_HINT` | (empty = autodetect) | Force family for Q4NX converter |

Example with overrides:

```bash
LLAMA_CPP_DIR=/opt/llama.cpp \
PYTHON_BIN=/path/to/venv-with-transformers/bin/python3 \
OUTPUT_DIR=/path/to/npu-models \
./generate_npu_gguf.sh "Qwen/Qwen2.5-7B-Instruct" "my-7b"
```

---

## Troubleshooting

### Linux generate_npu_gguf.sh

**`ModuleNotFoundError: No module named 'transformers'`**
Set `PYTHON_BIN` to a Python env with transformers:
```bash
PYTHON_BIN=/path/to/venv-with-transformers/bin/python3 ./generate_npu_gguf.sh ...
```

**`Cannot find llama-quantize binary`**
Set `LLAMA_QUANTIZE`:
```bash
LLAMA_QUANTIZE=engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-quantize \   # see engines/rocmfp4-llama/
./generate_npu_gguf.sh ...
```

**`Directory exists but has no config.json`**
Point to the model root dir, not a weights subdir. The dir must contain `config.json`.

**HF download fails**
Set `HF_DOWNLOAD_PYTHON` to a Python with huggingface_hub:
```bash
HF_DOWNLOAD_PYTHON=/path/to/venv-with-hf-hub/bin/python3 ./generate_npu_gguf.sh ...
```
Or pre-download the model and pass the local path.

### Windows convert_q4nx.py

See `WINDOWS_EXPORT.md` for the full Windows troubleshooting section.

### flm on Linux

**`flm list` doesn't show model after registration**
```bash
# Check if model_list.json was written correctly:
python3 -c "import json; ml=json.load(open('/opt/fastflowlm/share/flm/model_list.json')); print(list(ml['models'].keys()))"

# Try with explicit env var:
FLM_MODEL_PATH=/opt/fastflowlm/share/flm/model_list.json flm list
```

**Model appears in `flm list` but crashes on run**
Most likely the wrong family `.so` was selected. Check:
```bash
cat ~/.config/flm/models/your-model-NPU2/config.json | python3 -c "import sys,json; c=json.load(sys.stdin); print(c.get('model_type'))"
ls /opt/fastflowlm/lib/flm/ | grep npu
```
The `model_type` value must match an existing `lib<model_type>_npu.so`. If mismatched, reconvert with the correct `--family` flag.

**FLM update wipes model_list.json**
Keep your registration args in a script. Re-run `register_flm_model.py` after any FLM update. Example maintenance script:

```bash
#!/bin/bash
# re-register-after-flm-update.sh
sudo python3 npu-forge-workflow/register_flm_model.py \
  my-model-npu2 ~/.config/flm/models/my-model-NPU2 \
  --family qwen2 --param-size 7B --ctx 8192
```

---

## Live NPU safety note

The XDNA NPU has a single execution slot. If you run an always-on `flm`
service (a scheduled job, an offload endpoint), do not kill it or reuse its
port — concurrent hammering of one flm instance can crash it. This workflow is
read-only with respect to any live NPU service: it only writes to
`~/.config/flm/models/` and `/opt/fastflowlm/share/flm/model_list.json`.

When using `flm serve` for your custom model, pick an unused port:
```bash
flm serve my-model-npu2:default --port 52626
```
