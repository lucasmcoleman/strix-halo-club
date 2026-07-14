# GPT-OSS-120B (MXFP4_MOE)

The "only on 128GB unified memory" flagship: 120B MoE, ~60GB MXFP4_MOE GGUF.
Source: gghfez/gpt-oss-120b-Derestricted.MXFP4_MOE-gguf.

| Variant       | Status      | Headline           | Notes |
|---------------|-------------|--------------------|-------|
| llamacpp-rocm | benchmarked | ~49 tok/s (tg128)  | requires --fit off + --no-mmap (see Quirks) |

## Bench (2026-06-12, ROCm, llama-bench -mmp 0)

| Depth | pp512 (tok/s) | tg128 (tok/s) |
|-------|---------------|----------------|
| 0     | 479.3         | 49.0           |
| 4096  | 485.0         | 42.3           |
| 16384 | 302.1         | 27.6           |
| 32768 | 192.5         | 18.2           |

MoE pays off: tg128 is ~4.5x the dense Qwen3.6-27B despite 2x the on-disk size.

## Quirks
- **`--fit off` is REQUIRED** (2026-06-12): the default `--fit on` ("fitting params
  to device memory") hung for 60+ minutes on this model — one CPU core spinning,
  zero log output, load never completed. All layers/ctx are set explicitly in the
  overlay, so fit adds nothing. See open-questions #10.
- **`--no-mmap` is REQUIRED**: with mmap, the 60GB model needs ~60GB GTT **plus**
  ~60GB page cache — over the 122GB box total. The load degenerates to ~30MB/s
  small random reads (40+ min), and llama-bench thrashed 117GB of re-reads with
  the GPU at 0%. bench.sh now passes `-mmp 0` for llama-bench runs.
- Warm load (page cache primed) is ~30s; true cold-load time not yet measured.
- ctx-size 32768 starting point (not the model max); raise after benchmarking KV growth.
- MIN_FREE_GB=70: must not coexist with any other large model.
