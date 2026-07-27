# laguna-s21 -- Laguna-S-2.1 Chadrock ROCmFP4 StrixKVSpine V4

Poolside Laguna S 2.1 (118B-total / ~8B-active MoE, `laguna` architecture)
quantized to a 60.945 GiB ROCmFP4 GGUF. Agentic-coding / tool-use / long-context.

- HF: `jcbtc/Laguna-S-2.1-Chadrock-ROCmFP4-StrixKVSpine-V4-GGUF`
- Model file: `/server/ai/models/jcbtc/Laguna-S-2.1-Chadrock-ROCmFP4-StrixKVSpine-V4-GGUF/laguna-s-2.1-ROCmFP4-StrixKVSpine-v4.gguf`
- sha256: `ea1d854a72c47ec8e72c16ea91b8ff3cd5e1620b834df175f683c86f27dc26d6` (verified 2026-07-24)
- Port: 4820 (llama-swap host process), alias `laguna`

## Engine (clone-not-vendor)

Requires the Ciru ROCmFPX Vulkan Runtime V2 at `ciru-ai/ROCmFPX` commit
`090e317b4e2f998a9470faeb076cf841ba72b739` (branch
`agent/laguna-radv-device-lost-20260724`), cloned to
`engines/rocmfpx-laguna-src/` (gitignored). Despite the "ROCmFP4" name the
execution backend is Vulkan/RADV, not HIP: it does not load in stock llama.cpp
or the `rocmfp4-llama` HIP engine.

Build:

```bash
cd engines/rocmfpx-laguna-src
JOBS=8 BUILD_TYPE=Release scripts/build-laguna-strix-vulkan.sh
# produces build-laguna-strix-vulkan/bin/{llama-server,llama-cli,llama-bench,llama-quantize}
```

Note: the reference host's `ninja` in PATH is the depot_tools shim; supply a real
ninja (e.g. `pip install ninja` in a venv) ahead of it on PATH for the build.

## Serving

`serve.sh` delegates to the runtime's validated V2 "safe" runner
(`scripts/run-laguna-s21-rocmfp4-v4.sh`): Vulkan0, full offload, row split,
Flash Attention on, 131072 ctx (V2 validated safe lane), F16/F16 KV, batch 2048
/ ubatch 512, `GGML_VK_MAX_NODES_PER_SUBMIT=10`,
`GGML_VK_FA_MAX_WORKGROUPS_X_PER_DISPATCH=4`, reasoning off, `--jinja`, release
sampler (temp 1.0, top_p 1.0, top_k 20, min_p 0.0, repeat_penalty 1.0).

The model's 256K capacity is an experimental lane only
(`STABILITY_MODE=performance`); it has not passed the V2 full-depth gate.
