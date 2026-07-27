# fable-fusion-711 -- DavidAU Qwen3.6-27B Fable-Fusion-711 Uncensored Heretic (MTP, Q8_0)

Qwen3.6-27B finetune, NEO IMATRIX quant, Q8_0, with an embedded MTP
speculative-decoding head. Vision-capable via `mmproj-F32.gguf`.

- HF: `DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF`
- Model file: `Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-Q8_0.gguf` (28.16 GB)
- Port: 4821 (llama-swap host process), alias `fable-fusion-711`
- Engine: shared strix ROCm build, `engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server`

## MTP vs non-MTP decision (2026-07-25)

Both the MTP and non-MTP Q8_0 quants were downloaded and A/B benched on this
host. The MTP GGUF carries `nextn_predict_layers`; the non-MTP sibling does not.

DavidAU's stated rule: draft acceptance below 50% (at 2 predicted tokens) means
the regular GGUF is faster. Measured at `--spec-draft-n-max 2`:

| Run | Accepted / drafted | Acceptance |
|---|---|---|
| A | 504 / 562 | 89.7% |
| B | 490 / 541 | 90.6% |

At ~90% acceptance the MTP quant wins clearly. The non-MTP Q8_0 file was deleted
after the clean re-bench below.

## Clean re-bench, idle GPU (2026-07-26, authoritative)

3 canonical runs each, warm-up discarded, upstream-request count captured per phase;
a nonzero count means that phase is contaminated and its tok/s is not usable.

| Config | GEN tok/s | Mean | Interference | Usable |
|---|---|---:|---:|---|
| MTP n=2 | 7.27 / 7.29 / 7.38 | **7.31** | 0 | yes |
| MTP n=3 | 6.20 / 6.69 / 7.51 | n/a | 8 | no |
| non-MTP | 5.60 / 5.58 / 5.57 | **5.58** | 0 | yes |

**MTP n=2 is about 1.31x faster than the plain quant.** The MTP result is the
stronger of the two: it was measured with less free memory (30 GB, another model
resident) than the clean non-MTP run (82 GB), and still won.

Ceiling context: ~29.8 GB per token-pass against ~256 GB/s gives a ~8.6 tok/s
single-token ceiling. Plain decoding reaches ~65% of it, MTP ~85%. Both sane.

An earlier contended A/B suggested the two variants were within noise. That was a
methodology fault, not a real result: serving directly on a scratch port does not
trigger llama-swap group eviction, so an idle resident model stayed put and
handicapped whichever arm ran beside it.

## Sampler (load bearing)

DavidAU "thinking mode, general tasks" preset: temp 1.0, top_p 0.95, top_k 20,
min_p 0.0, repeat_penalty 1.0.

Keep `--temp` at or below 1.0 and `--repeat-penalty` at 1.0. The model card
states higher values degrade MTP acceptance, which is the entire reason this
quant is served instead of the plain one.

## Notes

- Benchmarked at `-c 32768`; served at `-c 131072` (model supports 262144
  natively). The Q4_K_M sibling recipe `qwen3.6-27b` runs 262144 with q8_0 KV on
  this host, so 131072 at Q8_0 has headroom.
- `--spec-draft-n-max` is set to 2, the value validated above. The `qwen3.6-27b`
  recipe uses 3; with ~90% acceptance a higher draft count may pay off, but it
  is untested here (`OQ`-style open question).
- Draft KV cache types (`-ctkd`/`-ctvd`) are deliberately left at default rather
  than copying qwopus's `q8_0`: that is an untested memory optimization for this
  model.
