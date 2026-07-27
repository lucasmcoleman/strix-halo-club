# fable-fusion-711 -- DavidAU Qwen3.6-27B Fable-Fusion-711 Uncensored Heretic (MTP, Q6_K)

Qwen3.6-27B finetune, NEO IMATRIX quant, Q6_K, with an embedded MTP
speculative-decoding head. Vision-capable via `mmproj-F32.gguf`.

- HF: `DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF`
- Model file: `Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-Q6_K.gguf` (22.38 GB)
- Port: 4821 (llama-swap host process), alias `fable-fusion-711`
- Engine: shared strix ROCm build, `engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server`

## MTP vs stock: NOT ESTABLISHED (Q6_K, 2026-07-27)

Status: **open**. The MTP quant is what the recipe currently serves, but the
claim that it is faster than the stock quant does not survive its own statistics.

Arms were interleaved, one run each per cycle, 4 cycles, alternating which arm
led, cooling to 70C before every server start.

| Cycle | MTP | Stock | Difference |
|---|---:|---:|---:|
| 1 | 6.27 | 5.83 | +0.44 |
| 2 | 8.10 | 6.00 | +2.10 |
| 3 | 7.63 | 5.71 | +1.92 |
| 4 | 6.22 | 6.40 | -0.18 |
| mean | 7.05 (sd 0.96) | 5.99 (sd 0.30) | +1.07 |

A paired t-test on the per-cycle differences gives t(3) = 1.92 against a critical
value of 3.182, a 95% CI of (-0.71, +2.85) which includes zero, and a sign test
of 3 wins in 4 at p = 0.625. **The effect is not established at n = 4.** The MTP
arm is also unstable on its own terms (cv 13.5%, range 6.22 to 8.10).

This was initially written up here as a "1.18x win" on the strength of the mean
difference alone. That was wrong, and `scripts/ab.sh` now refuses to emit a
verdict in this situation (`ab_verdict_paired` in `scripts/lib.sh`, calibrated
against exactly this dataset).

Draft acceptance is solid and not in dispute: 90.8 to 91.8% across all MTP runs.
Footprint: MTP 56 to 58GB resident against stock 33 to 34GB at `-c 131072`, which
is a real and measured difference regardless of the speed question.

To settle it: `scripts/ab.sh fable-fusion-711 serve <stock-recipe> serve 8`, or
reduce per-run noise. 8 or more cycles is the reasonable target.

### Why Q6_K and not Q8_0

Q8_0 was benched first and was faster (7.31 tok/s), but `-md <same file>` loads
the model twice, so Q8_0 needed about 84GB resident and only fit on an otherwise
quiet host; it OOMed once at load. Q6_K costs about 56GB for roughly the same
MTP rate, which is why it replaced Q8_0 here.

### Warning: do not run a sequential A/B on this host

A sequential run of this same Q6_K pair (all MTP runs, then all stock runs)
reported 6.21 against 6.00 and concluded "within noise". That was an artifact:
Tctl was 89C when the first arm started and 96.8C by the second, so the second
arm inherited a heat-soaked host. One stock run in that batch also showed pp of
27 tok/s against 84 on its siblings. Interleave the arms and cool between them,
or the thermal drift will exceed the effect being measured.

A second methodology trap, found earlier on the Q8_0 pair: serving directly on a
scratch port does NOT trigger llama-swap group eviction, so an idle resident
model stays put and silently handicaps whichever arm runs beside it. Check free
memory per arm, not just at the start of the session.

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
