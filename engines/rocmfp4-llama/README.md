# ROCmFP4 / ROCmFPX llama.cpp forks (clone-not-vendor)

Some recipes use llama.cpp forks with AMD-native quant formats for gfx1151
instead of the upstream containers. Neither checkout is vendored — clone them
yourself.

## ROCmFPX — the current engine

**[charlie12345/ROCmFPX](https://github.com/charlie12345/ROCmFPX)** is the
canonical repo for the ROCmFP3/4/6/8 quant family (HIP + Vulkan kernels,
qwen35 arch, MTP `--spec-type draft-mtp`). The qwopus-mq-q5 and
thinkingcap-mq-q5 recipes use it:

```bash
git clone https://github.com/charlie12345/ROCmFPX.git engines/rocmfpx-src   # gitignored
cd engines/rocmfpx-src
./scripts/build-strix-rocmfp4-mtp.sh          # gfx1151 build → build-strix-rocmfp4/
```

Recipes look for `engines/rocmfpx-src/build-strix-rocmfp4/bin/llama-server`
(override per-recipe with `ROCMFPX_BIN` in a `.local.env`).

## rocmfp4-llama — the validated historical fork

nex-n2-mini and the MTP training pipeline were validated against the earlier
[charlie12345/rocmfp4-llama](https://github.com/charlie12345/rocmfp4-llama)
fork (branch `mtp-rocmfp4-strix`). For exact reproduction:

```bash
git clone -b mtp-rocmfp4-strix https://github.com/charlie12345/rocmfp4-llama.git \
    engines/rocmfp4-llama-src        # this path is gitignored

# One local fix this repo depends on (MTP layer bid-remapping in
# convert_hf_to_gguf.py + an --fp8-as-q8 flag), not yet upstreamed:
git -C engines/rocmfp4-llama-src apply ../rocmfp4-llama/convert_hf_to_gguf-mtp.patch
```

Build (same flags the recipes assume, output in `build-strix-rocmfp4/`):

```bash
cd engines/rocmfp4-llama-src
cmake -B build-strix-rocmfp4 -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build-strix-rocmfp4 --target llama-server llama-quantize -j"$(nproc)"
```

Recipes reference the binary at
`engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server` relative to the
repo root. If you build elsewhere, override per-recipe (e.g. `NEX_LLAMA_BIN`
for nex-n2-mini).
