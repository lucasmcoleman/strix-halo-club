# fable-fusion-711 -- DavidAU Qwen3.6-27B Fable-Fusion-711 Uncensored Heretic (Q6_K, stock)

**Naming**: this is a Qwen3.6-27B derivative, not an Anthropic Fable model.
"Fable-Fusion" is DavidAU's label for a finetune whose training mix includes
Fable reasoning traces among other modifications. To keep that unambiguous,
every exposed identifier leads with the base model: the LiteLLM model name and
llama-swap aliases are `qwen3.6-27b-fable-fusion-711` (and
`qwen3.6-27b-fable-fusion`); bare `fable-*` aliases were removed 2026-07-28.
The recipe directory keeps the short `fable-fusion-711` name for continuity
with its git history.

Qwen3.6-27B finetune, NEO IMATRIX quant, Q6_K, stock (no speculative-decoding
head). The MTP sibling was removed 2026-07-27; see below. Vision-capable via
`mmproj-F32.gguf`.

- HF: `DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF`
- Model file: `Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-Q6_K.gguf` (21.96 GiB)
- Port: 4821 (llama-swap host process), alias `fable-fusion-711`
- Engine: shared strix ROCm build, `engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server`

## MTP vs stock: indistinguishable (Q6_K, resolved 2026-07-27)

Status: **resolved, no winner**. The MTP quant was what the recipe served at the
time of this test, but the claim that it is faster than the stock quant does
not survive its own statistics (see Outcome below for the decision this led to).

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

### 8-cycle evening run (2026-07-27, resolves the question)

A second interleaved run the same evening, same design (one run per arm per
cycle, alternating lead arm, cooling to 70C before every server start,
warm-up discarded per run), `AB_MAX_TOKENS=512`, temperature 0, llama-swap
stopped for the duration, this time at 8 cycles.

| Cycle | MTP (A) | Stock (B) | Difference |
|---|---:|---:|---:|
| 1 | 3.7747 | 2.9247 | +0.850 |
| 2 | 4.0868 | 3.1251 | +0.962 |
| 3 | 4.0604 | 4.9159 | -0.856 |
| 4 | 3.7195 | 3.3936 | +0.326 |
| 5 | 4.2867 | 3.1542 | +1.132 |
| 6 | 4.4032 | 5.5872 | -1.184 |
| 7 | 5.5886 | 4.7804 | +0.808 |
| 8 | 4.6627 | 4.9231 | -0.260 |
| mean | 4.323 (cv 13.9%) | 4.100 (cv 25.6%) | +0.222 |

A paired t-test on the 8 per-cycle differences gives mean diff +0.222, sd
0.886, se 0.313, t(7) = 0.710 against a critical value of 2.365, a 95% CI of
(-0.519, +0.963) which includes zero, and a sign test of 5 wins in 8 for MTP
at p = 0.727. **Still not established, now with double the cycles and more
statistical power behind the null.**

Both arms are unstable on identical runs, and by a wider margin than at 4
cycles: MTP cv 13.9% (range 3.7195 to 5.5886), stock cv 25.6% (range 2.9247
to 5.5872, close to a 2x spread top to bottom). At the 4-cycle count above
MTP looked like the noisier arm; at 8 cycles stock is. Resolving a mean
difference of +0.222 against a pooled sd of 0.886 would need roughly 90
cycles at this noise level, well past what is practical on a single host.

Evening absolute rates were also roughly 35% lower than the same afternoon's
4-cycle run above (MTP 6.27/8.10/7.63/6.22, stock 5.83/6.00/5.71/6.40, both
using 1200-token runs with server-default sampling rather than this run's 512
tokens at temperature 0) despite the same recipe and host. Background load
and run conditions dominate absolute tok/s on this host more than the quant
choice does; only paired, same-session comparisons are meaningful here, and
even those need far more cycles than 4 or 8 to settle a difference this small.

Per-cycle values were recovered by hand from the run log, not parsed from a
CSV: a `scripts/ab.sh` stdout-capture bug corrupted the live CSV this run
produced (fixed in `scripts/ab.sh` the same day; see the recovered file's
`.meta` for detail). Pointer to the recovered data is below.

This was initially written up here as a "1.18x win" on the strength of the mean
difference alone. That was wrong, and `scripts/ab.sh` now refuses to emit a
verdict in this situation (`ab_verdict_paired` in `scripts/lib.sh`, calibrated
against exactly this dataset).

Draft acceptance is solid and not in dispute: 90.8 to 91.8% across all MTP runs.
Footprint: MTP 56 to 58GB resident against stock 33 to 34GB at `-c 131072`, which
is a real and measured difference regardless of the speed question.

Recovered per-cycle data from the 8-cycle run that settled this:
[results/20260727-210641-ab-serve-vs-stock-recovered.csv](results/20260727-210641-ab-serve-vs-stock-recovered.csv).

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

### Standing conclusion

No speed difference between the MTP and stock quants is demonstrated at 4 or
8 interleaved cycles. The two files contain identical Q6_K weights, so quality
is identical by construction; only speed was ever in question. The established
differentiators are footprint (56 to 58GB resident for MTP against 33 to 34GB
for stock at `-c 131072`) and run-to-run variance, which is real but not fixed
to one arm: MTP was the noisier arm at 4 cycles (cv 13.5%) and stock was the
noisier arm at 8 cycles (cv 25.6% against MTP's 13.9%), consistent with the
evening-vs-afternoon rate drop above, host conditions move more than the quant
does. At the time of this test both files were retained and the recipe
continued to serve the MTP variant on the strength of its acceptance rate and
footprint headroom, not a demonstrated speed win. Revisit only if per-run
noise is reduced first (a dedicated idle window, or a lower-variance
measurement approach); running more cycles alone is not practical at roughly
90 cycles needed to resolve the observed difference.

### Outcome (2026-07-27, later the same day)

Given the indistinguishable verdict above, the user chose the smaller
footprint. The MTP file was deleted. The recipe now serves the stock Q6_K
quant (`Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-Q6_K.gguf`).
Restore path: git history commit 96ad7df (the FABLE_MTP mechanism this recipe
used to carry) plus re-downloading the MTP GGUF from
`DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF`
on Hugging Face.

## Sampler

DavidAU "thinking mode, general tasks" preset: temp 1.0, top_p 0.95, top_k 20,
min_p 0.0, repeat_penalty 1.0. This is DavidAU's recommended preset for the
model, not a setting this recipe depends on.

## Notes

- Benchmarked at `-c 32768`; served at `-c 131072` (model supports 262144
  natively). The Q4_K_M sibling recipe `qwen3.6-27b` runs 262144 with q8_0 KV on
  this host, so 131072 at Q8_0 has headroom.
- The MTP variant (removed 2026-07-27) used `--spec-draft-n-max 2`; `-md`
  loaded the model a second time as the draft, with draft KV cache types
  (`-ctkd`/`-ctvd`) set to `q8_0`. None of this applies to the stock recipe:
  there is no draft model to configure.
- `bench.sh` probe of the stock default (2026-07-28, idle GPU, exclusive
  window): 6.38/6.32/6.33 tok/s, mean 6.34, cv 0.5%
  (`results/20260728-102845-serve.csv`). For context, the interleaved A/B
  measured the stock arm at 5.99 tok/s mean (afternoon, 1200-token runs) and
  4.10 (evening, 512-token, temperature 0); absolute tok/s on this host is
  strongly session-dependent, so compare only within a session.
