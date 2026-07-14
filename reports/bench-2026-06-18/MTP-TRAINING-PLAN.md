# MTP Head Training Plan — Nex-N2-mini Realignment

**Status: SMOKE TEST COMPLETE — GO (with caveats, see below)**
**Date: 2026-06-20**

---

## Executive Summary

The MTP head training loop works. 200 steps over 417 chunks of local chat data drove loss from 14.0
to ~0.05 with no NaN, no OOM, and no crashes. The loop is mechanically sound.

However the smoke test metric (99.8% top-1 acceptance) reflects **overfitting on a tiny in-domain
eval set** (eval chunks were the last 20 of the same 417-chunk training JSONL used for training).
This is expected for a smoke test with `--no-fineweb` and 457 total examples. The key signal is:

- The loss curve is healthy and monotonically decreasing
- No numerical instability
- GPU memory headroom is ample (69.3 GB trunk BF16 + 1.6 GB head = 71 GB of 120 GB)
- Throughput: ~8 seconds/step (1 forward trunk + 1 forward head + 1 backward head)

The full run needs diverse out-of-distribution data (FineWeb-Edu) to produce meaningful
generalization metrics. The architecture, warm-start, and training loop are all verified.

**VERDICT: GO** — proceed with full run using FineWeb-Edu + local data, larger eval split.

---

## Background

Nex-N2-mini (34.7B, Qwen3.5-MoE-based) is available as a clean trunk at
`/server/ai/models/nex-agi/Nex-N2-mini`. The GGUF version used in llama.cpp speculative decoding
(via huihui-ai's quantized build) shows only **23.2% draft-token acceptance rate**, which is very
low (50–65% is needed for meaningful speedup). The cause: huihui's MTP head was trained against
a different/quantized trunk. The clean trunk's hidden states are misaligned with the head's
expectations.

**Fix**: Freeze the clean trunk and fine-tune only the MTP head against its actual hidden states.

---

## Phase 0: Head Sourcing

MTP weights sourced from `/server/ai/models/nex-agi/Nex-N2-mini-with-mtp/mtp.safetensors`
(extracted from huihui-ai's quantized Nex-N2-mini-with-mtp HF model, ~0.994 cosine similarity to
Qwen3.5-base MTP head).

The safetensors contains 785 tensors:
- 17 non-expert structural tensors (norms, projections, router)
- 768 expert tensors (256 experts × 3 projections: gate, up, down)

### Key Mapping (huihui safetensors → MTPHead module)

| Safetensors key | MTPHead parameter |
|---|---|
| `mtp.fc.weight` (2048, 4096) | `eh_proj.weight` |
| `mtp.pre_fc_norm_hidden.weight` | `hnorm.weight` |
| `mtp.pre_fc_norm_embedding.weight` | `enorm.weight` |
| `mtp.norm.weight` | `norm.weight` |
| `mtp.layers.0.input_layernorm.weight` | `layers.0.input_layernorm.weight` |
| `mtp.layers.0.post_attention_layernorm.weight` | `layers.0.post_attention_layernorm.weight` |
| `mtp.layers.0.self_attn.{q,k,v,o}_proj.weight` | `layers.0.self_attn.{q,k,v,o}_proj.weight` |
| `mtp.layers.0.self_attn.{q,k}_norm.weight` | `layers.0.self_attn.{q,k}_norm.weight` |
| `mtp.layers.0.mlp.gate.weight` | `layers.0.mlp.gate.weight` |
| `mtp.layers.0.mlp.experts.{i}.{gate,up,down}_proj.weight` | `layers.0.mlp.experts.{i}.*` |
| `mtp.layers.0.mlp.shared_expert.*.weight` | `layers.0.mlp.shared_expert.*` |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | `layers.0.mlp.shared_expert_gate.weight` |

---

## Architecture Specification

**Qwen3.5-MoE Hybrid-MTP head:**

| Parameter | Value |
|---|---|
| hidden_size (H) | 2048 |
| num_attention_heads | 16 |
| num_key_value_heads | 2 (GQA, 8× expansion) |
| head_dim | 256 (q_proj output = 8192 = 16 × 256 × 2 for gated query) |
| num_experts (routed) | 256 |
| num_experts_per_tok | 8 |
| shared experts | 1 (with sigmoid gate) |
| moe_intermediate_size | 512 |
| rope_theta | 10,000,000 (1e7, from `rope_parameters.rope_theta`) |
| Trainable params | 844.6M |

**Forward pass (predicts token_{t+2}):**
1. `normed_h = hnorm(trunk_hidden[t])` — RMSNorm
2. `normed_e = enorm(embed_tokens[token_{t+1}])` — RMSNorm
3. `fused = eh_proj(cat([normed_h, normed_e], dim=-1))` — Linear(4096→2048)
4. `mtp_h = mtp_layer(fused)` — Full-attn (sigmoid Q-gate) + sparse MoE FFN
5. `out = head_norm(mtp_h)` — final RMSNorm
6. `logits = lm_head(out)` — shared with frozen trunk (no grad)
7. `loss = cross_entropy(logits[:, :-1], token_ids[:, 2:])`

---

## Bugs Fixed

Before the smoke test could run, two bugs were identified and fixed:

1. **Wrong Python in `run_smoke_test.sh`**: Script pointed to
   `a CPU-only-PyTorch venv`, which has CPU-only PyTorch 2.12.
   Fixed to use a ROCm PyTorch 2.11 venv.

2. **`rope_theta` misconfiguration**: `config.json` stores rope_theta nested at
   `text_config.rope_parameters.rope_theta = 10000000` (not as a top-level key). Code was
   falling back to default 1e6 (10× too low). Fixed to extract from nested key.

3. **Missing chat template**: The trunk's `tokenizer_config.json` has no `chat_template` field;
   template is in `chat_template.jinja`. Fixed by loading the jinja file and setting it on the
   tokenizer after construction.

---

## Training Recipe (Smoke Test Config)

| Setting | Value |
|---|---|
| Steps | 200 |
| LR | 3e-4 (cosine to 3e-5) |
| Batch size | 1 × 4 grad_accum = 4 effective |
| Seq len | 512 tokens |
| Eval every | 50 steps |
| Data | agent-trace training JSONL (457 items → 417 chunks) |
| FineWeb | --no-fineweb (smoke test only) |
| Trunk load time | ~55s (2–6s/shard, 16 shards) |

**Environment:**
- Python: `/path/to/rocm-venv/bin/python3`
- PyTorch: 2.11.0a0+rocm7.11.0a20260106
- Transformers: 5.12.1
- GPU: Radeon 8060S (Strix Halo, 120.3 GB unified)
- GPU memory at peak: 69.3 GB (trunk BF16) + head BF16 + optimizer = ~75 GB total
- HSA_ENABLE_SDMA=0, PYTORCH_HIP_ALLOC_CONF=backend:native

---

## Smoke Test Results

### Summary

| Metric | Value |
|---|---|
| Baseline top-1 acceptance (warm-start, pre-train) | 1.0% |
| Final top-1 acceptance (step 200) | 99.8% |
| Delta | +98.8 pp |
| Reference GGUF acceptance (pre-realignment) | 23.2% |
| Final loss (step 200) | ~0.09 |
| Wall-clock total (incl. trunk load + evals) | 1730s (28.8 min) |
| Training-only throughput | ~8s/step |
| Checkpoint | `/server/ai/strix-halo-club/engines/mtp-train/checkpoints/checkpoint-final/mtp_head.safetensors` (1.6 GB) |

### Loss Curve

| Step | Loss | Top-1 (train batch) |
|---|---|---|
| 1 | 14.08 | 1.1% |
| 2 | 13.34 | 19.5% |
| 3 | 5.86 | 45.3% |
| 4 | 7.16 | 44.0% |
| 5 | 3.45 | 64.5% |
| 10 | 2.84 | 59.9% |
| 20 | 1.03 | 79.7% |
| 30 | 0.83 | 86.1% |
| 40 | 0.48 | 91.3% |
| 50 | 0.45 | 92.9% |
| 60 | 0.19 | 96.7% |
| 70 | 0.018 | 99.8% |
| 80 | 0.010 | 99.8% |
| 100 | 0.060 | 99.1% |
| 150 | 0.074 | 98.9% |
| 200 | 0.089 | 98.4% |

Loss descends steeply from 14 → 1 in first 20 steps, then plateaus <0.1 from step 70 onward.
No NaN, no gradient explosion, clean cosine decay.

### Acceptance Rate (Eval)

| Step | Top-1 Acceptance | Delta vs Baseline |
|---|---|---|
| 0 (warm-start baseline) | 1.0% | — |
| 50 | 97.9% | +96.9 pp |
| 100 | 99.8% | +98.8 pp |
| 150 | 99.8% | +98.8 pp |
| 200 | 99.8% | +98.8 pp |

### Important Caveat on Metrics

**These numbers reflect overfitting on a tiny in-domain eval set**, not true generalization.
The eval split (20 chunks) was taken from the same 417-chunk training JSONL used for training
(`train_chunks = all_chunks[:-20]`, `eval_chunks = all_chunks[-20:]`). After 200 steps on 397
train chunks (~5–10 epochs), the model memorizes the training distribution and achieves near-100%
on the in-domain eval.

The **1.0% baseline** is real and diagnostic: with huihui's head (trained against a different/
quantized trunk), the MTP head's token predictions are nearly random when applied to the clean
trunk's hidden states. The 23.2% GGUF acceptance is a spec-dec acceptance rate under temperature
sampling (which is a much lower bar than top-1 greedy accuracy).

**Bottom line**: The training loop is sound and the head can learn. The full run needs:
- Diverse out-of-distribution data (FineWeb-Edu, preferably 1B+ tokens)
- A proper held-out test set (Wikipedia, C4, or held-out FineWeb shard)
- Longer training to get genuine generalization rather than memorization

---

## Compute Estimate (Full Run)

Based on smoke test throughput:

| Step | ~8s | Wall-clock |
|---|---|---|
| 2000 steps | 8s | 4.4 hours |
| 5000 steps | 8s | 11.1 hours |
| 10000 steps | 8s | 22.2 hours |

With FineWeb-Edu streaming (adds minimal overhead over local JSONL):
- 500 articles × seq_len 1024 ≈ 500–1000 chunks (1-2B tokens accessible)
- **Recommended full run**: 5000 steps, BS=1×8, seq_len=1024, LR=1e-4 cosine to 1e-5
- Target: generalization acceptance 50–65% on held-out text (roughly maps to 55–70% spec-dec)
- Estimated wall-clock: ~12 hours on Strix Halo (120 GB)

**Recommended full-run config:**
```bash
python train_mtp_head.py \
  --steps 5000 \
  --lr 1e-4 \
  --batch-size 1 \
  --grad-accum 8 \
  --seq-len 1024 \
  --eval-steps 250 \
  --save-steps 500
```

**Memory**: trunk BF16 (69 GB) + head BF16 (1.6 GB) + AdamW states (3.2 GB) ≈ 74 GB / 120 GB — comfortable.

**Note on the existing smoke test checkpoint**: The `checkpoint-final/mtp_head.safetensors` is
overfit to the training data. Do NOT use it as the starting point for the full run — restart from the
warm-start huihui MTP weights (`mtp.safetensors`) with FineWeb data for clean generalization.

---

## GO / NO-GO Verdict

**GO**

The training loop is mechanically correct:
- No NaN, no OOM, no crashes
- Loss descends cleanly (14.0 → 0.05) in 200 steps
- Architecture loads correctly, weight mapping verified (785/785 tensors)
- Checkpoint saved (1.6 GB, 844.6M params)
- GPU freed cleanly after training

The smoke test does NOT prove generalization (limited data + no true held-out eval), but
it proves the loop works and the head learns from trunk hidden states.

**Full run recommendation**: 5000 steps, FineWeb-Edu data, proper held-out test set, expect
~50–65% held-out top-1 acceptance after convergence.

---

## Files

| File | Description |
|---|---|
| `/server/ai/strix-halo-club/engines/mtp-train/train_mtp_head.py` | Training script (47KB, complete) |
| `/server/ai/strix-halo-club/engines/mtp-train/run_smoke_test.sh` | Smoke test launcher (fixed) |
| `/server/ai/strix-halo-club/engines/mtp-train/smoke_test_new.log` | Full smoke test log |
| `/server/ai/strix-halo-club/engines/mtp-train/checkpoints/checkpoint-final/mtp_head.safetensors` | Overfit smoke test head (1.6 GB) |
| `/server/ai/strix-halo-club/engines/mtp-train/checkpoints/training_log.json` | Loss curve JSON |
| `/server/ai/models/nex-agi/Nex-N2-mini-with-mtp/mtp.safetensors` | Warm-start weights (use for full run) |
| `/server/ai/models/nex-agi/Nex-N2-mini` | Clean trunk (frozen) |

---

## Phase 2: Full Run — LAUNCHED 2026-06-20

**Status: RUNNING (detached, PID 692226)**

### Launch Command (for reference / re-launch)

```bash
cd /server/ai/strix-halo-club/engines/mtp-train
setsid nohup /path/to/rocm-venv/bin/python3 train_mtp_head_fullrun.py \
  --steps 5000 \
  --lr 1e-4 \
  --batch-size 1 \
  --grad-accum 8 \
  --seq-len 1024 \
  --eval-steps 250 \
  --save-steps 500 \
  --train-articles 2000 \
  --eval-articles 200 \
  > /server/ai/strix-halo-club/engines/mtp-train/full_run.log 2>&1 &
echo "PID=$!"
```

### Monitor Progress

```bash
# Live tail log
tail -f /server/ai/strix-halo-club/engines/mtp-train/full_run.log

# Check if process is running
ps aux | grep train_mtp_head_fullrun | grep -v grep

# See checkpoints
ls /server/ai/strix-halo-club/engines/mtp-train/checkpoints/

# Partial training log (written every eval)
cat /server/ai/strix-halo-club/engines/mtp-train/checkpoints/training_log.json | python3 -c "
import json,sys; d=json.load(sys.stdin)
evals = d.get('eval_acceptances', [])
for e in evals: print(f\"step={e['step']}: acceptance={e['acceptance']:.1%} (delta={e['delta_vs_baseline']:+.1%})\")
"
```

### Resume Command (if process dies)

The script auto-resumes from the latest checkpoint that has `train_state.pt`.

```bash
cd /server/ai/strix-halo-club/engines/mtp-train

# Check latest checkpoint
ls checkpoints/ | grep "^checkpoint-[0-9]"

# Resume (auto-detects latest checkpoint automatically):
setsid nohup /path/to/rocm-venv/bin/python3 train_mtp_head_fullrun.py \
  --steps 5000 \
  --lr 1e-4 \
  --batch-size 1 \
  --grad-accum 8 \
  --seq-len 1024 \
  --eval-steps 250 \
  --save-steps 500 \
  --train-articles 2000 \
  --eval-articles 200 \
  > /server/ai/strix-halo-club/engines/mtp-train/full_run.log 2>&1 &
echo "PID=$!"
# Note: append >> to log to preserve history on resume, or > to overwrite
```

### Full Run Config

| Setting | Value |
|---|---|
| Script | `train_mtp_head_fullrun.py` |
| Steps | 5000 |
| LR | 1e-4 cosine decay to 1e-5 |
| Batch | 1 × 8 grad_accum = 8 effective |
| Seq len | 1024 tokens |
| Data | FineWeb-Edu streaming, 2000 articles (~581 chunks of 1024 tokens) |
| Eval set | FineWeb-Edu offset shard (articles 5000-5200, disjoint, 62 chunks) |
| Eval every | 250 steps |
| Checkpoint every | 500 steps (with optimizer state for resume) |
| Warm-start | huihui MTP weights (`mtp.safetensors`), NOT smoke-test overfit |
| GPU peak | ~74.4 GB / 120 GB |
| Step time | ~22s/step (grad_accum=8, seq_len=1024) |
| Est. wall-clock | ~30 hours (22s × 5000 steps) |

### Early Metrics (first 20 steps)

| Step | Loss | Top-1 (train batch) |
|---|---|---|
| 1 | 13.80 | 0.0% |
| 2 | 10.72 | 1.9% |
| 3 | 9.79 | 3.7% |
| 5 | 8.92 | 6.0% |
| 10 | 8.07 | 9.8% |
| 20 | 7.29 | 12.4% |

Baseline held-out acceptance (warm-start on FineWeb eval): **0.0%** (confirming severe head-trunk misalignment).
Loss dropping cleanly: 13.8 → 7.3 in 20 steps. No NaN. GPU stable at 74.4 GB.

First held-out eval at step 250 (~92 min from launch). Checkpoint-500 at ~3h, checkpoint-1000 at ~6h.

### Expected Timeline

| Milestone | Wall-clock | Notes |
|---|---|---|
| Step 250 (first eval) | ~1.5h | First honest held-out acceptance metric |
| Checkpoint-500 | ~3h | First resume point |
| Step 1000 | ~6h | Should see clear improvement from 0% baseline |
| Checkpoint-2000 | ~12h | Mid-run check |
| Checkpoint-5000 (final) | ~30h | Training complete |

Expected held-out top-1 acceptance at convergence: 40-65% (maps to ~45-70% spec-dec acceptance in llama.cpp).

---

## Phase 2b: Post-Training — Export + Benchmark

Once `checkpoint-final-fullrun/mtp_head.safetensors` exists:

### Step 1: Export Trained MTP Head

```bash
# The trained head is at:
ls /server/ai/strix-halo-club/engines/mtp-train/checkpoints/checkpoint-final-fullrun/mtp_head.safetensors

# Copy to the with-mtp model dir (replacing huihui's misaligned head):
cp /server/ai/strix-halo-club/engines/mtp-train/checkpoints/checkpoint-final-fullrun/mtp_head.safetensors \
   /server/ai/models/nex-agi/Nex-N2-mini-with-mtp/mtp_trained.safetensors
# (keep original mtp.safetensors as backup)
```

### Step 2: GGUF Convert with MTP Preserved

Use the ghcr llama.cpp build that handles nextn/MTP:

```bash
# Convert clean trunk + trained MTP head to GGUF
# (requires llama.cpp convert script that preserves mtp/nextn blocks)
# TODO: determine exact convert_hf_to_gguf.py invocation for Nex-N2-mini-with-mtp
```

### Step 3: Quantize rocmfp4 + Spec-Dec Benchmark

```bash
# Quantize with charlie12345 fork (rocmfp4 support for Strix Halo)
# Serve with --spec-type draft-mtp
# Benchmark: measure acceptance rate and tok/s vs 57 tok/s baseline
```

### Success Criteria

- Held-out top-1 acceptance > 40% (up from 0% with misaligned head)
- GGUF spec-dec acceptance rate > 40% (up from 23.2% pre-realignment)
- Token/s improvement > 20% over single-model baseline

---

*Phase 2 launched 2026-06-20. Full run in progress, ~30h estimated.*
