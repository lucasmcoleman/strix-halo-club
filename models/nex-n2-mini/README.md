# Nex-N2-mini (ROCmFP4): agent daily driver, with a `<think>` shim

27B-class reasoning MoE (qwen3_5_moe arch) served as a **native host process**
through the ROCmFP4 llama.cpp fork: the FP4 tensor format needs the
charlie12345 fork (`engines/rocmfp4-llama/README.md`), not upstream llama.cpp.

| Variant | Status | Headline | Notes |
|---------|--------|----------|-------|
| serve (native) | verified | ~19.5 tok/s decode under load (busy box); 6–9s cold load, ~400ms TTFT | in daily production use behind llama-swap |

## The shim (why there are two processes)

Nex-N2's chat template *prefills* the opening `<think>` tag, so the model only
emits the closing `</think>`. The ROCmFP4 fork (build 9311) lacks
`thinking_forced_open` and can't reconstruct the opening tag server-side.
`nex_think_shim.py` is a thin reverse proxy that supervises the real
llama-server on an internal port (4824), listens on the public port (4814), and
re-inserts `<think>\n` into assistant output (streaming and non-streaming) so
clients get a properly paired think block.

Always stop the shim, not the llama-server child: the shim kills its child
on SIGTERM, and killing the child alone leaves a supervisor that respawns it.
This rule comes from two real incidents (see comments in `stop.sh`).

## Serving

```bash
./serve.sh    # shim on 4814, llama-server child on 4824
./stop.sh     # graceful stop (used as llama-swap cmdStop fallback)
```

- The shim needs a python with `aiohttp`. Pin one via `PYTHON_BIN` in a
  sibling `.local.env` (gitignored); defaults to `python3` on PATH.
- Model GGUF: `$MODELS_DIR/plunderstruck/Nex-N2-mini-ROCmFP4-GGUF/` (override
  with `NEX_GGUF`); fork binary override: `NEX_LLAMA_BIN`.
- Flags live in `nex_think_shim.py` (`LLAMA_CMD`): `-ngl 999 --flash-attn on
  --jinja --reasoning-format deepseek-legacy -c 131072 --parallel 1`.
- 128K f16 KV ≈ 10.7GB (2 KV heads, head_dim 256); total ≈ 30GB.
