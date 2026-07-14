# ds4 engine (native DeepSeek V4 Flash binary)

[antirez's "DwarfStar" engine](https://github.com/antirez/ds4) — clone and
build it natively for gfx1151 (reference host: /server/ai/ds4)
against a local rocm-sdk venv (TheRock nightly wheels — NOT system /opt/rocm,
which is a phantom install). Rebuild: /server/ai/ds4/build-rocm.sh

Binary: /server/ai/ds4/ds4-server (GPU via baked rpath, runs on host).
Serves OpenAI- and Anthropic-compatible APIs. Recipes use TYPE=native:
launch.sh starts the binary with a pidfile under .run/.

Memory: the 81GB IQ2_XXS model + 32GB disk KV cache means NOTHING ELSE can be
loaded alongside it on a 122GB box. launch.sh enforces a MIN_FREE_GB check.
