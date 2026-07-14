# vLLM engine (ROCm 7.2, gfx1151)

Image `vllm-rocm72:local` is built locally from ./Dockerfile (nightly PyTorch
ROCm 7.2 base; originally built for DiffusionGemma support). Rebuild:

    docker build -t vllm-rocm72:local engines/vllm/

The image already exists on the reference host — rebuilding is NOT part of foundation
setup. INHERITED settings worth testing (docs/open-questions.md):
`--gpu-memory-utilization=0.65`, `--enforce-eager`, `HSA_XNACK=1`.
