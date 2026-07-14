# llama.cpp engine (ROCm + Vulkan)

Upstream images, auto-tracking llama.cpp master:
- `ghcr.io/ggml-org/llama.cpp:server-rocm` (HIP, needs /dev/kfd + renderD128)
- `ghcr.io/ggml-org/llama.cpp:server-vulkan` (RADV, needs /dev/dri only)
- `full-rocm` / `full-vulkan` variants carry `llama-bench` (used by bench.sh)

Recipes extend the base service and supply ONLY model-specific config:
`container_name`, `ports`, `command`, `healthcheck`.

Image pinning: not pinned in v1 (tracks upstream). If an upstream update breaks
a recipe, pin that recipe's image via the overlay and file it in
docs/troubleshooting.md.
