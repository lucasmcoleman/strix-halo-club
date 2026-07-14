# Llama 3.2 3B on the NPU (via Lemonade/FLM)

This is the recipe behind the XDNA 2 NPU results in the top-level table.
Served by the always-on native Lemonade service (see engines/lemonade/):
scripts route to it, systemd owns its lifecycle.

| Variant  | Status | Headline | Notes |
|----------|--------|----------|-------|
| lemonade | benchmarked | ~23 tok/s (gen) | bare-completion bench, 2026-06-11; see caveat below |

**Caveat (2026-06-18 findings):** this benchmark predates the discovery
that the Lemonade wrapper breaks tool-calling and model pulls on Linux (the
NPU/FLM itself is fine; wrapper bugs, verified by retesting via native `flm`).
Plain generation, as measured here, works. For anything agentic, or any new
NPU deployment, use native `flm` instead: **docs/npu.md** has the full story
and a 9-model native-flm benchmark. On FLM, llama-family models don't emit
tool calls at all; tool-capable NPU models are Qwen-only.

## Quirks
- Model name MUST be `llama3.2-3b-FLM`: non-FLM names silently fall back off-NPU.
- API base is /api/v1 (not /v1).
- Runs alongside GPU models (NPU + its own modest RAM), so MIN_FREE_GB=0.
