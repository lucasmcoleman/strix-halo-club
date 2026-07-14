# Lemonade (legacy NPU wrapper): not recommended on Linux

Lemonade is AMD's serving wrapper; on Linux its NPU support is a layer over
FastFlowLM (`flm`). Testing ran it as a native systemd service (Lemonade
10.2.0 + FLM 0.9.41 + amdxdna, OpenAI API at `/api/v1`) and found the wrapper
broke things the underlying runtime does fine: broken model pulls,
tool-calling silently dropped (0/20 vs 75 for the same weights on GPU), and
an unload leak that orphaned its llama.cpp backend. All three are documented
with the evidence in **[docs/npu.md](../../docs/npu.md)**; the corrected
sweep via native `flm` is in `reports/hermes-npu-flm-report-2026-06-18.md`.

**Recommendation: serve NPU models with `flm` directly** (`flm pull` /
`flm serve`). This engine definition is kept because the
[llama3.2-3b-flm](../../models/llama3.2-3b-flm/) recipe was benchmarked
through it before the findings landed, and because Lemonade may still be
convenient as a single API multiplexing GPU+NPU backends, with the caveats
above.

Wrapper specifics (if you do run it):
- NPU execution requires `-FLM` model names (e.g. `llama3.2-3b-FLM`);
  non-FLM names silently fall back to other backends.
- It is a NATIVE systemd service, not a container. Recipes use TYPE=external:
  scripts only health-check and route to it; start/stop is systemd's job.
- Point `FLM_MODEL_PATH` (service env) at your FLM model directory.
