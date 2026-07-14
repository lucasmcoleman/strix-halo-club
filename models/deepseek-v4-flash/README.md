# DeepSeek V4 Flash (ds4 native)

81GB IQ2_XXS-imatrix + 3.6GB MTP head, served by the native ds4 binary
(see engines/ds4/). OpenAI + Anthropic compatible. model="deepseek-chat" maps
to non-thinking; "deepseek-v4-flash" maps to thinking.

| Variant | Status      | Headline         | Notes |
|---------|-------------|------------------|-------|
| native  | benchmarked | ~7.3 tok/s (gen) | port 18100 here; production llama-swap runs it on 18000 |

## Quirks
- On-disk KV cache (32GB at /server/ai/ds4/kvcache) is a first-class feature.
- MIN_FREE_GB=95: nothing else may be loaded. Production llama-swap solves this
  with exclusive groups; here launch.sh's memory check is the only guard.
- Cold load from disk takes several minutes (84.6GB reads).
- Bench 2026-06-12 (API probe, 3×256 tokens): 4.9 / 7.4 / 7.3 tok/s gen. The
  first request after load is ~33% slower (warmup); steady state ~7.3 tok/s.
- SIGTERM shutdown takes a few seconds (81GB teardown): the process lingers
  briefly after `launch.sh down` returns; port 18100 frees shortly after.
