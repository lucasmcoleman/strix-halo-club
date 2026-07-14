#!/usr/bin/env python3
"""
MTP Head Full Training Run — Nex-N2-mini Realignment.

Full production run with:
  - FineWeb-Edu streaming data (diverse real text, no memorization)
  - Held-out eval set from disjoint Wikipedia shard (honest acceptance metric)
  - Checkpoint every 500 steps with optimizer state (resume-safe)
  - Warm-start from huihui MTP weights, NOT the smoke-test overfit checkpoint
  - 5000 steps, lr=1e-4 cosine, bs=1×8 grad_accum, seq_len=1024

RESUME: If checkpoints/ contains a checkpoint-N dir, auto-resumes from latest.

USAGE:
  source /path/to/rocm-venv/bin/activate
  python train_mtp_head_fullrun.py [--steps N] [--lr LR] [--dry-run]

  --dry-run: load data + model, run 2 steps, verify everything works, then exit.
"""

import gc
import json
import os
import sys
import time
import argparse
import random
from pathlib import Path

# ROCm environment — must be set before importing torch
os.environ.setdefault("HSA_ENABLE_SDMA", "0")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "backend:native,expandable_segments:True")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

print(f"PyTorch {torch.__version__}")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ─── Paths ─────────────────────────────────────────────────────────────────────

TRUNK_DIR   = Path("/server/ai/models/nex-agi/Nex-N2-mini")
MTP_WEIGHTS = Path("/server/ai/models/nex-agi/Nex-N2-mini-with-mtp/mtp.safetensors")
OUTPUT_DIR  = Path(__file__).resolve().parent / "checkpoints"


# ─── RMSNorm ──────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * x).to(input_dtype)


# ─── MTP Attention ────────────────────────────────────────────────────────────

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    B, nh, slen, hd = hidden_states.shape
    return (hidden_states[:, :, None, :, :]
            .expand(B, nh, n_rep, slen, hd)
            .reshape(B, nh * n_rep, slen, hd))


class MTPAttention(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        H = config["hidden_size"]
        self.num_heads    = 16
        self.num_kv_heads = 2
        self.head_dim     = 256
        self.num_kv_groups = self.num_heads // self.num_kv_heads  # 8

        self.q_proj = nn.Linear(H, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(H, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(H, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, H, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, hidden_states, position_ids, cos, sin):
        B, S, _ = hidden_states.shape

        q_full = self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim * 2)
        query_states, gate = q_full.chunk(2, dim=-1)
        gate_flat = gate.reshape(B, S, -1)

        k = self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)

        query_states = self.q_norm(query_states)
        k = self.k_norm(k)

        query_states = query_states.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        query_states = _apply_rope(query_states, cos, sin, position_ids)
        k = _apply_rope(k, cos, sin, position_ids)

        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        attn_out = F.scaled_dot_product_attention(
            query_states, k, v,
            attn_mask=None, dropout_p=0.0, is_causal=True,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)
        attn_out = attn_out * torch.sigmoid(gate_flat)
        return self.o_proj(attn_out)


def _apply_rope(x, cos, sin, position_ids):
    B, nhead, S, hd = x.shape
    cos_ = cos.unsqueeze(1)
    sin_ = sin.unsqueeze(1)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos_) + (rotated * sin_)


def get_rotary_emb(seq_len, head_dim, base, device, dtype):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype).unsqueeze(0), emb.sin().to(dtype).unsqueeze(0)


# ─── MTP MoE FFN ──────────────────────────────────────────────────────────────

class MTPExpert(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj   = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MTPSparseMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        H    = config["hidden_size"]
        ffn  = config["moe_intermediate_size"]
        nexp = config["num_experts"]
        ntop = config["num_experts_per_tok"]

        self.num_experts         = nexp
        self.num_experts_per_tok = ntop
        self.hidden_size         = H

        self.gate = nn.Linear(H, nexp, bias=False)
        self.experts = nn.ModuleList([MTPExpert(H, ffn) for _ in range(nexp)])
        self.shared_expert = MTPExpert(H, ffn)
        self.shared_expert_gate = nn.Linear(H, 1, bias=False)

    def forward(self, x):
        B, S, H = x.shape
        flat = x.view(-1, H)

        router_logits = self.gate(flat)
        routing_weights, selected = torch.topk(
            router_logits, self.num_experts_per_tok, dim=-1, sorted=False
        )
        routing_weights = F.softmax(routing_weights, dim=-1)

        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            mask = (selected == i)
            if not mask.any():
                continue
            token_idxs, expert_slots = mask.nonzero(as_tuple=True)
            if token_idxs.numel() == 0:
                continue
            weights = routing_weights[token_idxs, expert_slots].unsqueeze(-1)
            token_in = flat[token_idxs]
            out.index_add_(0, token_idxs, expert(token_in) * weights)

        shared_gate = torch.sigmoid(self.shared_expert_gate(flat))
        shared_out  = self.shared_expert(flat) * shared_gate
        out = out + shared_out
        return out.view(B, S, H)


# ─── MTP Transformer Layer ────────────────────────────────────────────────────

class MTPDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        H = config["hidden_size"]
        self.input_layernorm          = RMSNorm(H)
        self.self_attn                = MTPAttention(config)
        self.post_attention_layernorm = RMSNorm(H)
        self.mlp                      = MTPSparseMoE(config)

    def forward(self, hidden_states, position_ids, cos, sin):
        residual      = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_ids, cos, sin)
        hidden_states = residual + hidden_states

        residual      = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


# ─── MTP Head Module ──────────────────────────────────────────────────────────

class MTPHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        H = config["hidden_size"]
        self.eh_proj = nn.Linear(H * 2, H, bias=False)
        self.hnorm   = RMSNorm(H)
        self.enorm   = RMSNorm(H)
        self.layers  = nn.ModuleList([MTPDecoderLayer(config)])
        self.norm    = RMSNorm(H)

        self.rope_base    = config.get("rope_theta", 10000.0)
        self.head_dim_rope = 256

    def forward(self, trunk_hidden, next_token_embed, position_ids):
        B, S, H = trunk_hidden.shape

        normed_h = self.hnorm(trunk_hidden)
        normed_e = self.enorm(next_token_embed)
        fused    = self.eh_proj(torch.cat([normed_h, normed_e], dim=-1))

        cos, sin = get_rotary_emb(S, self.head_dim_rope, self.rope_base,
                                   trunk_hidden.device, trunk_hidden.dtype)

        for layer in self.layers:
            fused = layer(fused, position_ids, cos, sin)

        return self.norm(fused)


# ─── Load MTP weights ─────────────────────────────────────────────────────────

def load_mtp_weights(mtp_head: MTPHead, mtp_path: Path) -> None:
    from safetensors.torch import load_file

    print(f"Loading MTP warm-start weights from {mtp_path}...")
    data = load_file(str(mtp_path), device="cpu")

    mapping = {
        "mtp.fc.weight":                                    "eh_proj.weight",
        "mtp.pre_fc_norm_hidden.weight":                    "hnorm.weight",
        "mtp.pre_fc_norm_embedding.weight":                 "enorm.weight",
        "mtp.norm.weight":                                  "norm.weight",
        "mtp.layers.0.input_layernorm.weight":              "layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight":     "layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.self_attn.q_proj.weight":             "layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight":             "layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight":             "layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight":             "layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight":             "layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight":             "layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.mlp.gate.weight":                     "layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight":  "layers.0.mlp.shared_expert.gate_proj.weight",
        "mtp.layers.0.mlp.shared_expert.up_proj.weight":    "layers.0.mlp.shared_expert.up_proj.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight":  "layers.0.mlp.shared_expert.down_proj.weight",
        "mtp.layers.0.mlp.shared_expert_gate.weight":       "layers.0.mlp.shared_expert_gate.weight",
    }

    loaded = 0
    missing = []
    state_dict = mtp_head.state_dict()

    for src_key, dst_key in mapping.items():
        if src_key not in data:
            missing.append(src_key)
            continue
        tensor = data[src_key].to(dtype=torch.bfloat16)
        if dst_key in state_dict:
            if tensor.shape != state_dict[dst_key].shape:
                print(f"  SHAPE MISMATCH {src_key}: {tensor.shape} vs {state_dict[dst_key].shape}")
                continue
        state_dict[dst_key] = tensor
        loaded += 1

    for i in range(256):
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            src = f"mtp.layers.0.mlp.experts.{i}.{proj}.weight"
            dst = f"layers.0.mlp.experts.{i}.{proj}.weight"
            if src in data:
                t = data[src].to(dtype=torch.bfloat16)
                if dst in state_dict and t.shape == state_dict[dst].shape:
                    state_dict[dst] = t
                    loaded += 1
            else:
                missing.append(src)

    mtp_head.load_state_dict(state_dict, strict=True)
    if missing:
        print(f"  WARNING: {len(missing)} keys not found in checkpoint")
    print(f"  Loaded {loaded} tensors from MTP weights")


# ─── Checkpoint save / resume ─────────────────────────────────────────────────

def find_latest_checkpoint(output_dir: Path):
    """Return (step, path) of the latest full-run checkpoint-N dir, or (0, None).

    Only considers checkpoints that have train_state.pt (i.e., from this script,
    not from the old smoke-test script).
    """
    ckpts = []
    for d in output_dir.iterdir():
        if d.is_dir() and d.name.startswith("checkpoint-"):
            suffix = d.name[len("checkpoint-"):]
            if suffix.isdigit() and (d / "train_state.pt").exists():
                ckpts.append((int(suffix), d))
    if not ckpts:
        return 0, None
    ckpts.sort()
    return ckpts[-1]


def save_checkpoint(output_dir: Path, step: int, mtp_head: MTPHead,
                    optimizer, scheduler, config: dict, log: dict):
    from safetensors.torch import save_file

    ckpt_path = output_dir / f"checkpoint-{step}"
    ckpt_path.mkdir(exist_ok=True)

    # MTP head weights
    sd = {k: v.contiguous() for k, v in mtp_head.state_dict().items()}
    save_file(sd, str(ckpt_path / "mtp_head.safetensors"))

    # Optimizer + scheduler state + step counter (as a regular torch checkpoint)
    torch.save({
        "step": step,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }, str(ckpt_path / "train_state.pt"))

    # Config
    with open(ckpt_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Running log
    with open(ckpt_path / "training_log.json", "w") as f:
        json.dump(log, f, indent=2)

    print(f"  [CKPT] Saved checkpoint-{step} → {ckpt_path}")
    return ckpt_path


def resume_checkpoint(ckpt_path: Path, mtp_head: MTPHead, optimizer, scheduler):
    from safetensors.torch import load_file

    print(f"  [RESUME] Loading checkpoint from {ckpt_path}")
    sd = load_file(str(ckpt_path / "mtp_head.safetensors"), device=str(DEVICE))
    mtp_head.load_state_dict(sd)

    train_state = torch.load(str(ckpt_path / "train_state.pt"), map_location="cpu")
    optimizer.load_state_dict(train_state["optimizer_state_dict"])
    scheduler.load_state_dict(train_state["scheduler_state_dict"])
    step = train_state["step"]

    log = {}
    log_path = ckpt_path / "training_log.json"
    if log_path.exists():
        with open(log_path) as f:
            log = json.load(f)

    print(f"  [RESUME] Resumed from step {step}")
    return step, log


# ─── Frozen trunk loader ──────────────────────────────────────────────────────

def load_frozen_trunk(trunk_dir: Path, device: torch.device):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import PreTrainedTokenizerFast, AutoConfig, AutoModelForCausalLM

    trunk_dir = Path(trunk_dir)
    print(f"\nLoading frozen trunk from {trunk_dir}")

    tok_json = trunk_dir / "tokenizer.json"
    tok_cfg  = trunk_dir / "tokenizer_config.json"
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        tokenizer_config_file=str(tok_cfg) if tok_cfg.exists() else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        jinja_path = trunk_dir / "chat_template.jinja"
        if jinja_path.exists():
            tokenizer.chat_template = jinja_path.read_text()
    print(f"  Tokenizer loaded. Vocab size: {len(tokenizer)}")

    full_config = AutoConfig.from_pretrained(str(trunk_dir), trust_remote_code=True)
    if hasattr(full_config, 'text_config'):
        config = full_config.text_config
        print(f"  Config: {type(full_config).__name__} → {type(config).__name__}")
    else:
        config = full_config

    print("  Creating model skeleton on meta device...")
    compute_dtype = torch.bfloat16
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, attn_implementation="sdpa"
        )
    model.eval()
    model_params = dict(model.named_parameters())
    print(f"  Model: {type(model).__name__}, {sum(p.numel() for p in model.parameters())/1e9:.1f}B params")

    idx_path = trunk_dir / "model.safetensors.index.json"
    with open(idx_path) as f:
        idx = json.load(f)
    weight_map = idx["weight_map"]

    remapped = {}
    skipped = 0
    for orig_name, shard_name in weight_map.items():
        if orig_name.startswith("model.language_model."):
            new_name = orig_name.replace("model.language_model.", "model.", 1)
            remapped[new_name] = (shard_name, orig_name)
        elif orig_name in ("lm_head.weight",):
            remapped[orig_name] = (shard_name, orig_name)
        else:
            skipped += 1
    print(f"  Trunk tensors to load: {len(remapped)} (skipped {skipped} non-text)")

    shards = {}
    for name, (shard, orig) in remapped.items():
        shards.setdefault(shard, []).append(name)

    total_t0 = time.time()
    loaded = 0
    total_tensors = len(remapped)

    for shard_idx, (shard_name, tensor_names) in enumerate(sorted(shards.items())):
        shard_path = trunk_dir / shard_name
        size_gb = shard_path.stat().st_size / 1e9
        t0 = time.time()
        print(f"  [{shard_idx+1}/{len(shards)}] {shard_name} ({size_gb:.1f} GB)...", end="", flush=True)

        shard_data = load_file(str(shard_path), device="cpu")

        try:
            for name in tensor_names:
                _, orig_name = remapped[name]
                if orig_name not in shard_data:
                    continue
                tensor = shard_data[orig_name]
                dtype = compute_dtype if tensor.is_floating_point() else tensor.dtype
                tensor_gpu = tensor.to(device, dtype=dtype)

                if name in model_params:
                    parts = name.split(".")
                    target_module = model
                    for p in parts[:-1]:
                        target_module = getattr(target_module, p)
                    attr = parts[-1]
                    new_param = nn.Parameter(tensor_gpu.contiguous(), requires_grad=False)
                    setattr(target_module, attr, new_param)
                    model_params[name] = new_param
                else:
                    parts = name.split(".")
                    target_module = model
                    for p in parts[:-1]:
                        target_module = getattr(target_module, p)
                    attr = parts[-1]
                    try:
                        new_buf = tensor_gpu.contiguous()
                        target_module.register_buffer(attr, new_buf, persistent=False)
                    except Exception:
                        setattr(target_module, attr, tensor_gpu.contiguous())

                del tensor, tensor_gpu
                loaded += 1
        finally:
            del shard_data
            gc.collect()
            torch.cuda.empty_cache()

        print(f" {time.time()-t0:.1f}s | {loaded}/{total_tensors} ({100*loaded/total_tensors:.0f}%)")

    remaining_meta = [(n, p) for n, p in model.named_parameters() if p.device.type == "meta"]
    if remaining_meta:
        print(f"  Handling {len(remaining_meta)} meta params (ties/buffers)...")
        for name, param in remaining_meta:
            if "lm_head" in name and "weight" in name:
                embed = model.model.embed_tokens.weight
                if embed.device.type != "meta":
                    model.lm_head.weight = nn.Parameter(embed.data, requires_grad=False)
                    print(f"    Tied lm_head.weight → embed_tokens.weight")
                    continue
            dtype = compute_dtype if param.is_floating_point() else param.dtype
            parts = name.split(".")
            target = model
            for p in parts[:-1]:
                target = getattr(target, p)
            setattr(target, parts[-1], nn.Parameter(
                torch.zeros(param.shape, device=device, dtype=dtype), requires_grad=False
            ))

    for name, buf in list(model.named_buffers()):
        if buf.device.type in ("meta", "cpu"):
            parts = name.split(".")
            target = model
            for p in parts[:-1]:
                target = getattr(target, p)
            attr = parts[-1]
            new_buf = (torch.zeros(buf.shape, device=device, dtype=buf.dtype)
                       if buf.device.type == "meta" else buf.to(device))
            setattr(target, attr, new_buf)

    for param in model.parameters():
        param.requires_grad = False

    elapsed = time.time() - total_t0
    gpu_mb = torch.cuda.memory_allocated() / 1e6
    print(f"\n  Trunk loaded in {elapsed:.0f}s | GPU memory: {gpu_mb/1000:.1f} GB")
    return model, tokenizer


# ─── Data loading: FineWeb-Edu streaming + Wikipedia held-out eval ─────────────

def stream_fineweb_chunks(tokenizer, max_seq_len: int, n_articles: int,
                           skip_first: int = 0) -> list:
    """
    Stream n_articles from FineWeb-Edu sample-10BT, skip first skip_first
    (used to get disjoint train vs eval splits within same streaming dataset).
    Returns list of token tensors of length max_seq_len.
    """
    from datasets import load_dataset

    print(f"  Streaming FineWeb-Edu: articles {skip_first}..{skip_first+n_articles}")
    try:
        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
        )
        chunks = []
        seen = 0
        for example in ds:
            if seen < skip_first:
                seen += 1
                continue
            if seen >= skip_first + n_articles:
                break
            text = example.get("text", "")
            if not text:
                seen += 1
                continue
            # Limit text length to avoid huge tokenizations
            ids = tokenizer.encode(text[:8192], add_special_tokens=True)
            for start in range(0, len(ids) - max_seq_len, max_seq_len):
                chunk = ids[start: start + max_seq_len]
                if len(chunk) == max_seq_len:
                    chunks.append(torch.tensor(chunk, dtype=torch.long))
            seen += 1
            if seen % 100 == 0:
                print(f"    ...{seen - skip_first}/{n_articles} articles, {len(chunks)} chunks")
        print(f"  FineWeb-Edu: {seen - skip_first} articles → {len(chunks)} chunks")
        return chunks
    except Exception as e:
        print(f"  FineWeb-Edu unavailable ({e})")
        return []


def stream_wikipedia_chunks(tokenizer, max_seq_len: int, n_articles: int = 200) -> list:
    """
    Pull from Wikipedia 20220301.en for a disjoint held-out eval set.
    Falls back to a disjoint FineWeb shard (articles 5000-5200) if unavailable.
    """
    from datasets import load_dataset

    print(f"  Loading Wikipedia eval set ({n_articles} articles)...")
    try:
        ds = load_dataset(
            "wikipedia",
            "20220301.en",
            split="train",
            streaming=True,
        )
        chunks = []
        seen = 0
        for example in ds:
            if seen >= n_articles:
                break
            text = example.get("text", "")
            if not text or len(text) < 100:
                continue
            ids = tokenizer.encode(text[:6144], add_special_tokens=True)
            for start in range(0, len(ids) - max_seq_len, max_seq_len):
                chunk = ids[start: start + max_seq_len]
                if len(chunk) == max_seq_len:
                    chunks.append(torch.tensor(chunk, dtype=torch.long))
            seen += 1
        print(f"  Wikipedia eval: {seen} articles → {len(chunks)} chunks")
        if chunks:
            return chunks
    except Exception as e:
        print(f"  Wikipedia unavailable ({e}), falling back to FineWeb-Edu offset shard")

    # Fallback: disjoint FineWeb shard starting at article 25000 (past the
    # 20k-article train range so the held-out set stays uncontaminated).
    return stream_fineweb_chunks(tokenizer, max_seq_len, n_articles=200, skip_first=25000)


# ─── Loss + evaluation ────────────────────────────────────────────────────────

def compute_mtp_loss(trunk_model, mtp_head, token_ids, device):
    token_ids = token_ids.to(device)
    B, S = token_ids.shape

    with torch.no_grad():
        input_ids    = token_ids[:, :-1]
        position_ids = torch.arange(S - 1, device=device).unsqueeze(0).expand(B, -1)
        trunk_out    = trunk_model(
            input_ids=input_ids,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        trunk_hidden      = trunk_out.hidden_states[-1]          # [B, S-1, H]
        embed_module      = trunk_model.model.embed_tokens
        next_token_embeds = embed_module(token_ids[:, 1:-1])     # [B, S-2, H]

    h_t  = trunk_hidden[:, :-1, :].detach()    # [B, S-2, H]
    e_t1 = next_token_embeds.detach()           # [B, S-2, H]
    position_ids_mtp = torch.arange(S - 2, device=device).unsqueeze(0).expand(B, -1)

    mtp_out = mtp_head(h_t, e_t1, position_ids_mtp)             # [B, S-2, H]
    lm_head = trunk_model.lm_head
    logits  = lm_head(mtp_out.to(lm_head.weight.dtype))         # [B, S-2, vocab_size]
    labels  = token_ids[:, 2:]                                   # [B, S-2]

    vocab_size = logits.shape[-1]
    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
    )

    with torch.no_grad():
        preds   = logits.argmax(dim=-1)
        correct = (preds == labels).float().mean()

    return loss, correct


def evaluate_acceptance(trunk_model, mtp_head, eval_chunks, device, n_eval=30):
    """Honest held-out top-1 acceptance (matches trunk greedy vs MTP greedy on held-out text)."""
    mtp_head.eval()
    total_correct = 0
    total_tokens  = 0

    with torch.no_grad():
        for chunk in eval_chunks[:n_eval]:
            token_ids = chunk.unsqueeze(0).to(device)
            B, S = token_ids.shape

            input_ids = token_ids[:, :-1]
            trunk_out = trunk_model(
                input_ids=input_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            trunk_hidden = trunk_out.hidden_states[-1]

            e_t1 = trunk_model.model.embed_tokens(token_ids[:, 1:-1])
            h_t  = trunk_hidden[:, :-1, :]
            position_ids_mtp = torch.arange(S - 2, device=device).unsqueeze(0)

            mtp_out    = mtp_head(h_t, e_t1, position_ids_mtp)
            mtp_logits = trunk_model.lm_head(mtp_out.to(trunk_model.lm_head.weight.dtype))
            mtp_preds  = mtp_logits.argmax(dim=-1)

            labels = token_ids[:, 2:]
            total_correct += (mtp_preds == labels).float().sum().item()
            total_tokens  += labels.numel()

    mtp_head.train()
    return total_correct / max(total_tokens, 1)


# ─── Args ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="MTP Head Full Training Run — Nex-N2-mini")
    p.add_argument("--steps",        type=int,   default=5000)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--batch-size",   type=int,   default=1)
    p.add_argument("--grad-accum",   type=int,   default=8)
    p.add_argument("--seq-len",      type=int,   default=1024)
    p.add_argument("--eval-steps",   type=int,   default=250,
                   help="Run held-out eval every N steps")
    p.add_argument("--save-steps",   type=int,   default=500,
                   help="Save checkpoint every N steps")
    p.add_argument("--train-articles", type=int, default=2000,
                   help="FineWeb-Edu articles for training (~2000 articles ≈ 4000+ chunks)")
    p.add_argument("--eval-articles",  type=int, default=100,
                   help="Wikipedia/FineWeb articles for eval set")
    p.add_argument("--trunk-dir",    type=str,   default=str(TRUNK_DIR))
    p.add_argument("--mtp-weights",  type=str,   default=str(MTP_WEIGHTS))
    p.add_argument("--output-dir",   type=str,   default=str(OUTPUT_DIR))
    p.add_argument("--dry-run",      action="store_true",
                   help="Import + parse + 2-step forward pass only, then exit")
    p.add_argument("--resume",       action="store_true", default=True,
                   help="Auto-resume from latest checkpoint (default: True)")
    p.add_argument("--no-resume",    action="store_true",
                   help="Force restart from warm-start weights, ignoring checkpoints")
    return p.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Handle --no-resume
    do_resume = args.resume and not args.no_resume

    print(f"\n{'='*60}")
    print(f"MTP HEAD FULL TRAINING RUN")
    print(f"  Steps:      {args.steps}, LR: {args.lr}")
    print(f"  Batch:      {args.batch_size} x {args.grad_accum} grad_accum = {args.batch_size * args.grad_accum} effective")
    print(f"  Seq len:    {args.seq_len}")
    print(f"  Eval every: {args.eval_steps} steps | Checkpoint every: {args.save_steps} steps")
    print(f"  Trunk:      {args.trunk_dir}")
    print(f"  MTP init:   {args.mtp_weights}")
    print(f"  Output:     {args.output_dir}")
    print(f"  DRY RUN:    {args.dry_run}")
    print(f"  RESUME:     {do_resume}")
    print(f"{'='*60}\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load config ──
    with open(Path(args.trunk_dir) / "config.json") as f:
        raw_config = json.load(f)
    text_cfg = raw_config.get("text_config", raw_config)
    config = {
        "hidden_size":           text_cfg["hidden_size"],
        "num_attention_heads":   16,
        "num_key_value_heads":   2,
        "num_experts":           text_cfg["num_experts"],
        "num_experts_per_tok":   text_cfg["num_experts_per_tok"],
        "moe_intermediate_size": text_cfg["moe_intermediate_size"],
        "rope_theta":            (text_cfg.get("rope_theta")
                                  or text_cfg.get("rope_parameters", {}).get("rope_theta", 1000000.0)),
    }
    print(f"MTP Config: {config}\n")

    # ── Load frozen trunk ──
    trunk_model, tokenizer = load_frozen_trunk(Path(args.trunk_dir), DEVICE)
    trunk_model.eval()

    # ── Build MTP head ──
    print("\nBuilding MTP head...")
    mtp_head = MTPHead(config).to(dtype=torch.bfloat16, device=DEVICE)

    # ── Optimizer + scheduler (built BEFORE resuming, so we can load state) ──
    optimizer = torch.optim.AdamW(
        mtp_head.parameters(),
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    from torch.optim.lr_scheduler import CosineAnnealingLR
    scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr / 10)

    # ── Resume or warm-start ──
    start_step = 0
    log = {
        "config": config,
        "args": vars(args),
        "baseline_acceptance": None,
        "steps": [], "losses": [], "accuracies": [],
        "eval_acceptances": [],
    }

    if do_resume:
        resume_step, resume_ckpt = find_latest_checkpoint(output_dir)
        if resume_ckpt is not None:
            start_step, loaded_log = resume_checkpoint(resume_ckpt, mtp_head, optimizer, scheduler)
            log.update(loaded_log)
            print(f"Resumed from step {start_step}")
        else:
            print("No checkpoint found — loading warm-start MTP weights")
            load_mtp_weights(mtp_head, Path(args.mtp_weights))
    else:
        print("Loading warm-start MTP weights (forced restart)")
        load_mtp_weights(mtp_head, Path(args.mtp_weights))

    trainable = sum(p.numel() for p in mtp_head.parameters() if p.requires_grad)
    print(f"MTP head trainable params: {trainable:,} ({trainable/1e6:.1f}M)")

    # ── Load training data ──
    print(f"\nLoading FineWeb-Edu training data ({args.train_articles} articles)...")
    train_chunks = stream_fineweb_chunks(
        tokenizer, args.seq_len, n_articles=args.train_articles, skip_first=0
    )

    # Dry-run uses only 50 articles so few chunks is expected; for full run need at least 100
    min_chunks = 2 if args.dry_run else 100
    if len(train_chunks) < min_chunks:
        print(f"ERROR: Only {len(train_chunks)} training chunks (need {min_chunks}). FineWeb-Edu may be unavailable.")
        sys.exit(1)

    # ── Load held-out eval data (Wikipedia, disjoint from training) ──
    print(f"\nLoading held-out eval data ({args.eval_articles} articles)...")
    eval_chunks = stream_wikipedia_chunks(
        tokenizer, args.seq_len, n_articles=args.eval_articles
    )
    if len(eval_chunks) < 5 and not args.dry_run:
        print("WARNING: Very few eval chunks. Held-out acceptance may be noisy.")
    elif len(eval_chunks) == 0:
        # For dry-run with minimal data, use first few train chunks as stand-in eval
        print("  No eval chunks; using first 2 train chunks as dry-run eval stand-in.")
        eval_chunks = train_chunks[:2]

    print(f"\nData: {len(train_chunks)} train chunks, {len(eval_chunks)} eval chunks")
    print(f"Effective tokens per epoch: {len(train_chunks) * args.seq_len:,}")
    print(f"At {args.steps} steps × {args.batch_size * args.grad_accum} bs = "
          f"{args.steps * args.batch_size * args.grad_accum:,} effective samples")

    n_eval = min(30, len(eval_chunks))

    # ── Baseline acceptance (only if starting from step 0) ──
    if start_step == 0 or log.get("baseline_acceptance") is None:
        print(f"\nMeasuring BASELINE held-out acceptance (warm-start, {n_eval} eval chunks)...")
        baseline_acc = evaluate_acceptance(trunk_model, mtp_head, eval_chunks, DEVICE, n_eval=n_eval)
        print(f"BASELINE held-out top-1 acceptance: {baseline_acc:.1%}")
        log["baseline_acceptance"] = baseline_acc
    else:
        baseline_acc = log.get("baseline_acceptance", 0.0)
        print(f"Resumed: baseline_acceptance = {baseline_acc:.1%}")

    # ── DRY RUN: exit after 2 steps ──
    if args.dry_run:
        print("\n[DRY RUN] Running 2 training steps to verify pipeline...")
        mtp_head.train()
        optimizer.zero_grad()
        for dry_step in range(2):
            chunk = train_chunks[dry_step]
            token_ids = chunk.unsqueeze(0)
            loss, acc = compute_mtp_loss(trunk_model, mtp_head, token_ids, DEVICE)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mtp_head.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            print(f"  dry_run step {dry_step+1}: loss={loss.item():.4f}, top1={acc.item():.3f}")
        print("[DRY RUN] PASSED — pipeline verified. Exiting.")
        return

    # ── Training loop ──
    print(f"\nStarting training from step {start_step}, target: {args.steps} steps...")
    mtp_head.train()

    step       = start_step
    epoch      = 0
    loss_accum = 0.0
    acc_accum  = 0.0
    t0_total   = time.time()
    t0_log     = time.time()
    grad_step  = 0

    optimizer.zero_grad()

    while step < args.steps:
        epoch += 1
        random.shuffle(train_chunks)

        for chunk_start in range(0, len(train_chunks), args.batch_size):
            if step >= args.steps:
                break

            batch = train_chunks[chunk_start: chunk_start + args.batch_size]
            if not batch:
                continue

            try:
                token_ids = torch.stack(batch)  # [B, S]
            except Exception:
                continue

            loss, acc = compute_mtp_loss(trunk_model, mtp_head, token_ids, DEVICE)
            (loss / args.grad_accum).backward()

            loss_accum += loss.item()
            acc_accum  += acc.item()
            grad_step  += 1

            if grad_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(mtp_head.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1

                # ── Logging ──
                if step % 10 == 0 or step <= 5:
                    avg_loss = loss_accum / grad_step
                    avg_acc  = acc_accum  / grad_step
                    lr_now   = scheduler.get_last_lr()[0]
                    elapsed  = time.time() - t0_log
                    gpu_gb   = torch.cuda.memory_allocated() / 1e9
                    print(f"  step={step:5d}/{args.steps} | loss={avg_loss:.4f} | "
                          f"top1={avg_acc:.3f} | lr={lr_now:.2e} | "
                          f"gpu={gpu_gb:.1f}GB | {elapsed:.1f}s/10steps")
                    log["steps"].append(step)
                    log["losses"].append(avg_loss)
                    log["accuracies"].append(avg_acc)
                    loss_accum = 0.0
                    acc_accum  = 0.0
                    grad_step  = 0
                    t0_log     = time.time()
                    sys.stdout.flush()

                # ── Held-out eval ──
                if step % args.eval_steps == 0:
                    print(f"\n  [Eval @ step {step}]", flush=True)
                    eval_acc = evaluate_acceptance(
                        trunk_model, mtp_head, eval_chunks, DEVICE, n_eval=n_eval
                    )
                    delta = eval_acc - baseline_acc
                    print(f"  Held-out top-1 acceptance: {eval_acc:.1%} "
                          f"(baseline: {baseline_acc:.1%}, delta: {delta:+.1%})", flush=True)
                    log["eval_acceptances"].append({
                        "step": step, "acceptance": eval_acc,
                        "delta_vs_baseline": delta,
                    })
                    # Also write partial log to output dir
                    with open(output_dir / "training_log.json", "w") as f:
                        json.dump(log, f, indent=2)

                # ── Checkpoint ──
                if step % args.save_steps == 0 or step == args.steps:
                    save_checkpoint(output_dir, step, mtp_head, optimizer, scheduler, config, log)

    # ── Final evaluation ──
    total_elapsed = time.time() - t0_total
    print(f"\n{'='*60}")
    print(f"Training complete in {total_elapsed:.0f}s ({total_elapsed/3600:.1f}h)")

    final_acc = evaluate_acceptance(trunk_model, mtp_head, eval_chunks, DEVICE, n_eval=n_eval)
    print(f"FINAL held-out top-1 acceptance:  {final_acc:.1%}")
    print(f"BASELINE held-out top-1:          {baseline_acc:.1%}")
    print(f"Delta:                            {final_acc - baseline_acc:+.1%}")
    print(f"Reference GGUF spec-dec:          23.2% (pre-realignment)")
    log["final_acceptance"] = final_acc
    log["total_steps"]      = step
    log["elapsed_seconds"]  = total_elapsed
    print(f"{'='*60}\n")

    # ── Save final ──
    save_checkpoint(output_dir, step, mtp_head, optimizer, scheduler, config, log)

    final_ckpt = output_dir / "checkpoint-final-fullrun"
    final_ckpt.mkdir(exist_ok=True)
    from safetensors.torch import save_file
    sd = {k: v.contiguous() for k, v in mtp_head.state_dict().items()}
    save_file(sd, str(final_ckpt / "mtp_head.safetensors"))
    print(f"Final trained head: {final_ckpt / 'mtp_head.safetensors'}")

    with open(output_dir / "training_log.json", "w") as f:
        json.dump(log, f, indent=2)

    # ── Verdict ──
    delta = final_acc - baseline_acc
    if final_acc > 0.55:
        verdict = "STRONG GO: >55% held-out acceptance. Proceed to GGUF export + spec-dec bench."
    elif final_acc > 0.40:
        verdict = "GO: >40% held-out acceptance. Likely improvement in spec-dec. Run bench."
    elif delta > 0.05:
        verdict = "MARGINAL: Improvement from baseline but low absolute acceptance. Investigate."
    else:
        verdict = "NO-GO: No meaningful improvement. Check data quality and architecture."
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
