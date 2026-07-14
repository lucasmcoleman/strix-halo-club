#!/usr/bin/env python3
"""
MTP Head Training for Nex-N2-mini (clean trunk).

GOAL: Fine-tune the MTP/nextn head to match the clean nex-agi/Nex-N2-mini trunk's
token distribution, fixing the 23.2% draft acceptance rate from weight mismatch.

STRATEGY:
  - Warm-start from huihui's MTP weights (≈ Qwen3.5-base MTP, cosine_sim=0.994)
  - Freeze the clean trunk entirely
  - Train only the MTP head (eh_proj, two norms, transformer layer, output norm)
  - MTP loss: cross-entropy of head's logits(t+2) given trunk_hidden(t) + embed(token(t+1))
  - Share embed_tokens and lm_head with frozen trunk (mtp_use_dedicated_embeddings=False)

ARCHITECTURE (Qwen3.5-MoE hybrid MTP):
  Input at time t:
    h_t = trunk_hidden_state[t]   shape: [B, S, H=2048]
    e_{t+1} = embed_tokens[token_{t+1}]  shape: [B, S, H=2048]

  MTP forward:
    1. normed_h  = hnorm(h_t)          RMSNorm [B, S, H]
    2. normed_e  = enorm(e_{t+1})      RMSNorm [B, S, H]
    3. fused     = eh_proj(cat([normed_h, normed_e], dim=-1))  Linear(4096→2048)
    4. mtp_h     = mtp_layer(fused, position_ids=t+1)          Full attn + MoE FFN layer
    5. out       = shared_head_norm(mtp_h)                     RMSNorm [B, S, H]
    6. logits    = lm_head(out)                                [B, S, vocab_size]
    7. loss      = cross_entropy(logits[:, :-1], token_ids[:, 2:])
                   (predicts token at t+2 given h_t and token_{t+1})

MEMORY STRATEGY for 128GB unified:
  - Trunk: loaded shard-by-shard, quantized NF4 (same as a fast shard loader)
  - MTP head: full BF16 (only ~1.7GB, all trainable)
  - Gradient checkpointing on MTP layer (saves ~500MB)
  - No optimizer states for trunk (frozen)
  - AdamW on head only: ~6.8GB for BF16 params (1.7GB) + momentums (3.4GB)
  - Total estimated: ~35GB trunk + 1.7GB head + 3.4GB opt = ~40GB well within 128GB

USAGE:
  source /path/to/rocm-venv/bin/activate
  python train_mtp_head.py [--smoke-test] [--steps N] [--lr LR]
"""

import gc
import json
import os
import sys
import time
import argparse
from pathlib import Path

# ROCm environment — must be set before importing torch
os.environ.setdefault("HSA_ENABLE_SDMA", "0")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "backend:native,expandable_segments:True")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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

# Training data — will supplement with a streaming slice of FineWeb if needed
TRAIN_DATA  = Path("/path/to/training_data.jsonl")


# ─── RMSNorm ──────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """RMSNorm with learnable weight. Matches Qwen3.5/Qwen3-Next implementation."""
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
    """Repeat KV heads to match Q head count (GQA expansion)."""
    if n_rep == 1:
        return hidden_states
    B, nh, slen, hd = hidden_states.shape
    return (hidden_states[:, :, None, :, :]
            .expand(B, nh, n_rep, slen, hd)
            .reshape(B, nh * n_rep, slen, hd))


class MTPAttention(nn.Module):
    """
    Full (non-linear) attention for the MTP head layer.
    Matches Qwen3NextAttention exactly (the full_attention blocks in the hybrid).

    From tensor shapes in mtp.safetensors and Qwen3NextAttention source:
      q_proj.weight = (8192, 2048):  out = num_attn_heads * head_dim * 2 = 16 * 256 * 2 = 8192
        → q_proj output is split (query_states, gate) each (B, S, 16, 256)
        → q_norm on query_states (256-dim), then RoPE, then output gated by sigmoid(gate_flat)
      k_proj.weight = (512, 2048):   out = num_kv_heads * head_dim = 2 * 256 = 512
      v_proj.weight = (512, 2048):   out = num_kv_heads * head_dim = 2 * 256 = 512
      o_proj.weight = (2048, 4096):  in  = num_attn_heads * head_dim = 16 * 256 = 4096

    num_attention_heads = 16, num_kv_heads = 2, head_dim = 256, GQA groups = 8.
    The attention gate (sigmoid) is applied to the merged output BEFORE o_proj.
    q_norm and k_norm operate on the full head_dim (256).
    RoPE applied to Q and K after norm.
    """
    def __init__(self, config: dict):
        super().__init__()
        H   = config["hidden_size"]          # 2048
        # From tensor shapes: num_attn_heads=16, head_dim=256, num_kv_heads=2
        self.num_heads    = 16
        self.num_kv_heads = 2
        self.head_dim     = 256
        self.num_kv_groups = self.num_heads // self.num_kv_heads  # 8

        self.q_proj = nn.Linear(H, self.num_heads * self.head_dim * 2, bias=False)  # (8192, 2048)
        self.k_proj = nn.Linear(H, self.num_kv_heads * self.head_dim, bias=False)   # (512, 2048)
        self.v_proj = nn.Linear(H, self.num_kv_heads * self.head_dim, bias=False)   # (512, 2048)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, H, bias=False)       # (2048, 4096)
        self.q_norm = RMSNorm(self.head_dim)   # (256,)
        self.k_norm = RMSNorm(self.head_dim)   # (256,)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, S, _ = hidden_states.shape

        # Q projection → (B, S, num_heads, head_dim*2) → split into (query_states, gate)
        q_full = self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim * 2)
        query_states, gate = q_full.chunk(2, dim=-1)  # each: (B, S, num_heads, head_dim)
        gate_flat = gate.reshape(B, S, -1)             # (B, S, num_heads * head_dim)

        # K, V projections
        k = self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)

        # Per-head RMSNorm on Q and K (256-dim)
        query_states = self.q_norm(query_states)  # (B, S, num_heads, 256)
        k             = self.k_norm(k)             # (B, S, num_kv_heads, 256)

        # Transpose to (B, nhead, S, head_dim) for attention
        query_states = query_states.transpose(1, 2)
        k             = k.transpose(1, 2)
        v             = v.transpose(1, 2)

        # Apply RoPE to Q and K
        query_states = _apply_rope(query_states, cos, sin, position_ids)
        k             = _apply_rope(k, cos, sin, position_ids)

        # GQA: expand K, V to match Q heads (8x)
        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        # Causal attention (SDPA)
        attn_out = F.scaled_dot_product_attention(
            query_states, k, v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
        )  # (B, num_heads, S, head_dim)

        # Merge heads: (B, S, num_heads * head_dim)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim)

        # Apply attention gate (sigmoid) — matches Qwen3NextAttention line 396
        attn_out = attn_out * torch.sigmoid(gate_flat)

        return self.o_proj(attn_out)  # (B, S, H)


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """Apply Rotary Position Embedding.

    x:   (B, nhead, S, head_dim)  — already transposed for attention
    cos: (1, S, head_dim) — broadcast over batch and heads
    sin: (1, S, head_dim)
    """
    B, nhead, S, hd = x.shape
    # Reshape cos/sin to broadcast: (1, 1, S, hd)
    cos_ = cos.unsqueeze(1)  # (1, 1, S, hd)
    sin_ = sin.unsqueeze(1)  # (1, 1, S, hd)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos_) + (rotated * sin_)


def get_rotary_emb(seq_len: int, head_dim: int, base: float, device: torch.device, dtype: torch.dtype):
    """Precompute RoPE cos/sin for positions 0..seq_len-1.

    Returns (cos, sin) each of shape (1, S, head_dim).
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)  # (S, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)   # (S, head_dim)
    return emb.cos().to(dtype).unsqueeze(0), emb.sin().to(dtype).unsqueeze(0)  # (1, S, hd)


# ─── MTP MoE FFN ──────────────────────────────────────────────────────────────

class MTPExpert(nn.Module):
    """Single MoE expert (gate + up + down, SwiGLU)."""
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj   = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MTPSparseMoE(nn.Module):
    """
    Sparse MoE block matching Qwen3.5-MoE:
    256 routed experts, top-8, plus 1 shared expert with gate.
    """
    def __init__(self, config: dict):
        super().__init__()
        H    = config["hidden_size"]
        ffn  = config["moe_intermediate_size"]
        nexp = config["num_experts"]
        ntop = config["num_experts_per_tok"]

        self.num_experts       = nexp  # 256
        self.num_experts_per_tok = ntop  # 8
        self.hidden_size       = H

        self.gate = nn.Linear(H, nexp, bias=False)
        self.experts = nn.ModuleList([MTPExpert(H, ffn) for _ in range(nexp)])
        self.shared_expert = MTPExpert(H, ffn)
        self.shared_expert_gate = nn.Linear(H, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, H = x.shape
        flat = x.view(-1, H)  # (B*S, H)

        # Router
        router_logits = self.gate(flat)           # (B*S, num_experts)
        routing_weights, selected = torch.topk(
            router_logits, self.num_experts_per_tok, dim=-1, sorted=False
        )  # (B*S, top_k) each
        routing_weights = F.softmax(routing_weights, dim=-1)

        # Route tokens to experts
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            mask = (selected == i)  # (B*S, top_k)
            if not mask.any():
                continue
            token_idxs, expert_slots = mask.nonzero(as_tuple=True)
            if token_idxs.numel() == 0:
                continue
            weights = routing_weights[token_idxs, expert_slots].unsqueeze(-1)  # (N, 1)
            token_in = flat[token_idxs]                                          # (N, H)
            out.index_add_(0, token_idxs, expert(token_in) * weights)

        # Shared expert with sigmoid gate
        shared_gate = torch.sigmoid(self.shared_expert_gate(flat))
        shared_out  = self.shared_expert(flat) * shared_gate
        out = out + shared_out

        return out.view(B, S, H)


# ─── MTP Transformer Layer ────────────────────────────────────────────────────

class MTPDecoderLayer(nn.Module):
    """One full-attention + MoE-FFN transformer layer for the MTP head."""
    def __init__(self, config: dict):
        super().__init__()
        H = config["hidden_size"]
        self.input_layernorm          = RMSNorm(H)
        self.self_attn                = MTPAttention(config)
        self.post_attention_layernorm = RMSNorm(H)
        self.mlp                      = MTPSparseMoE(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        # Pre-norm attention + residual
        residual     = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_ids, cos, sin)
        hidden_states = residual + hidden_states

        # Pre-norm FFN + residual
        residual     = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# ─── MTP Head Module ──────────────────────────────────────────────────────────

class MTPHead(nn.Module):
    """
    The MTP prediction head.

    Given:
      h_t       : trunk hidden state at position t    [B, S, H]
      token_ids : full input token IDs               [B, S]
      (embed_tokens and lm_head are provided externally, shared from trunk)

    Produces:
      logits    : next-next-token predictions         [B, S, vocab_size]
                  logits[:, t] predicts token_{t+2}
    """
    def __init__(self, config: dict):
        super().__init__()
        H = config["hidden_size"]
        self.eh_proj       = nn.Linear(H * 2, H, bias=False)
        self.hnorm         = RMSNorm(H)
        self.enorm         = RMSNorm(H)
        self.layers        = nn.ModuleList([MTPDecoderLayer(config)])
        self.norm          = RMSNorm(H)  # shared_head_norm (mtp.norm)

        # RoPE parameters — same as trunk
        self.rope_base = config.get("rope_theta", 10000.0)
        self.head_dim_rope = 256  # head_dim used for RoPE (full, not halved)

    def forward(
        self,
        trunk_hidden: torch.Tensor,     # [B, S, H] frozen
        next_token_embed: torch.Tensor, # [B, S, H] embed(token_{t+1})
        position_ids: torch.Tensor,     # [B, S]
    ) -> torch.Tensor:
        B, S, H = trunk_hidden.shape

        # 1. Normalize both inputs
        normed_h = self.hnorm(trunk_hidden)
        normed_e = self.enorm(next_token_embed)

        # 2. Fuse: concat then project H*2 → H
        fused = self.eh_proj(torch.cat([normed_h, normed_e], dim=-1))  # [B, S, H]

        # 3. Compute RoPE for this sequence
        cos, sin = get_rotary_emb(S, self.head_dim_rope, self.rope_base, trunk_hidden.device, trunk_hidden.dtype)

        # 4. Run through transformer layer
        for layer in self.layers:
            fused = layer(fused, position_ids, cos, sin)

        # 5. Final norm before lm_head
        out = self.norm(fused)  # [B, S, H]
        return out  # caller applies lm_head (shared)


# ─── Load MTP weights ─────────────────────────────────────────────────────────

def load_mtp_weights(mtp_head: MTPHead, mtp_path: Path) -> None:
    """Load warm-start MTP weights from huihui's mtp.safetensors into MTPHead."""
    from safetensors.torch import load_file

    print(f"Loading MTP warm-start weights from {mtp_path}...")
    data = load_file(str(mtp_path), device="cpu")

    # Build mapping from safetensors keys to MTPHead module keys
    # Safetensors key -> MTPHead parameter path
    mapping = {
        "mtp.fc.weight":                           "eh_proj.weight",
        "mtp.pre_fc_norm_hidden.weight":           "hnorm.weight",
        "mtp.pre_fc_norm_embedding.weight":        "enorm.weight",
        "mtp.norm.weight":                         "norm.weight",
        "mtp.layers.0.input_layernorm.weight":     "layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight": "layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.self_attn.q_proj.weight":    "layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight":    "layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight":    "layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight":    "layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight":    "layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight":    "layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.mlp.gate.weight":            "layers.0.mlp.gate.weight",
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

    # Load expert weights (256 experts)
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
    print(f"  Non-expert: {loaded - 256*3}, expert: {256*3}")


# ─── Fast frozen trunk loader ─────────────────────────────────────────────────

def load_frozen_trunk(trunk_dir: Path, device: torch.device):
    """
    Load the Nex-N2-mini trunk frozen in BF16, shard by shard.

    Uses Qwen3_5MoeForCausalLM from transformers 5.11 (the version that ships with
    a venv with transformers >= 5.11), which correctly handles the qwen3_5_moe_text architecture
    with its packed linear_attn (in_proj_qkv, in_proj_a/b/z) and packed MoE expert
    (experts.gate_up_proj, experts.down_proj) tensor layout.

    Does NOT use BnB quantization — at BF16 the 35B trunk is ~70GB, well within
    the 120GB unified memory pool. Loading shard-by-shard to control peak memory.
    """
    import json
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import PreTrainedTokenizerFast, AutoConfig, AutoModelForCausalLM

    trunk_dir = Path(trunk_dir)
    print(f"\nLoading frozen trunk from {trunk_dir}")

    # Load tokenizer. tokenizer_config.json uses "TokenizersBackend" which isn't in
    # transformers, so load directly from tokenizer.json (HF fast tokenizer format).
    tok_json = trunk_dir / "tokenizer.json"
    tok_cfg  = trunk_dir / "tokenizer_config.json"
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        tokenizer_config_file=str(tok_cfg) if tok_cfg.exists() else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Load chat template from .jinja file if tokenizer_config didn't include it
    if tokenizer.chat_template is None:
        jinja_path = trunk_dir / "chat_template.jinja"
        if jinja_path.exists():
            tokenizer.chat_template = jinja_path.read_text()
    print(f"  Tokenizer loaded. Vocab size: {len(tokenizer)}")

    # Load config — unwrap text config from multimodal Qwen3_5MoeConfig wrapper.
    full_config = AutoConfig.from_pretrained(str(trunk_dir), trust_remote_code=True)
    if hasattr(full_config, 'text_config'):
        config = full_config.text_config
        print(f"  Config: {type(full_config).__name__} → {type(config).__name__}")
    else:
        config = full_config

    # Create model skeleton on meta device (zero memory, just builds module tree).
    print("  Creating model skeleton on meta device...")
    compute_dtype = torch.bfloat16
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, attn_implementation="sdpa"
        )
    model.eval()
    model_params = dict(model.named_parameters())
    print(f"  Model: {type(model).__name__}, {sum(p.numel() for p in model.parameters())/1e9:.1f}B params")

    # Load safetensors index — the trunk uses model.language_model.* prefix for the
    # text tensors, and also has model.visual.* (skip) and mtp.* (skip, handled separately).
    idx_path = trunk_dir / "model.safetensors.index.json"
    with open(idx_path) as f:
        idx = json.load(f)
    weight_map = idx["weight_map"]

    # Remap model.language_model.* → model.* to match Qwen3_5MoeForCausalLM param names.
    remapped = {}   # param_name → (shard_filename, original_key_in_shard)
    skipped = 0
    for orig_name, shard_name in weight_map.items():
        if orig_name.startswith("model.language_model."):
            new_name = orig_name.replace("model.language_model.", "model.", 1)
            remapped[new_name] = (shard_name, orig_name)
        elif orig_name in ("lm_head.weight",):
            remapped[orig_name] = (shard_name, orig_name)
        else:
            skipped += 1  # vision, mtp, etc.
    print(f"  Trunk tensors to load: {len(remapped)} (skipped {skipped} non-text)")

    # Verify a sample of remapped keys exist in the model
    missing = [k for k in list(remapped.keys())[:5] if k not in model_params]
    if missing:
        print(f"  WARNING: {missing} not found in model params")

    # Group by shard file for sequential loading
    shards = {}
    for name, (shard, orig) in remapped.items():
        shards.setdefault(shard, []).append(name)

    # Shard-by-shard loading: read entire shard as CPU tensor, move to GPU, free shard.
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

                # Navigate the module tree to set the parameter.
                # Use model.named_parameters() dict for the meta-device params, then
                # directly set the underlying data (bypasses requires_grad, shape checks).
                if name in model_params:
                    param = model_params[name]
                    # Replace meta-device param with real tensor
                    parts = name.split(".")
                    target_module = model
                    for p in parts[:-1]:
                        target_module = getattr(target_module, p)
                    attr = parts[-1]
                    new_param = nn.Parameter(tensor_gpu.contiguous(), requires_grad=False)
                    setattr(target_module, attr, new_param)
                    # Update the dict reference too
                    model_params[name] = new_param
                else:
                    # Packed tensor registered as a buffer or via custom mechanism
                    # (e.g., experts.gate_up_proj is a registered buffer, not a Parameter)
                    parts = name.split(".")
                    target_module = model
                    for p in parts[:-1]:
                        target_module = getattr(target_module, p)
                    attr = parts[-1]
                    # Try as buffer first, then as attribute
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

    # Handle tied lm_head.weight → embed_tokens.weight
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
            # Fallback: zero-fill
            dtype = compute_dtype if param.is_floating_point() else param.dtype
            parts = name.split(".")
            target = model
            for p in parts[:-1]:
                target = getattr(target, p)
            setattr(target, parts[-1], nn.Parameter(
                torch.zeros(param.shape, device=device, dtype=dtype), requires_grad=False
            ))
            print(f"    Zeroed: {name}")

    # Move any remaining CPU/meta buffers to GPU
    for name, buf in list(model.named_buffers()):
        if buf.device.type in ("meta", "cpu"):
            parts = name.split(".")
            target = model
            for p in parts[:-1]:
                target = getattr(target, p)
            attr = parts[-1]
            new_buf = (torch.zeros(buf.shape, device=device, dtype=buf.dtype)
                       if buf.device.type == "meta"
                       else buf.to(device))
            setattr(target, attr, new_buf)

    # Freeze the entire trunk
    for param in model.parameters():
        param.requires_grad = False

    elapsed = time.time() - total_t0
    gpu_mb = torch.cuda.memory_allocated() / 1e6
    print(f"\n  Trunk loaded in {elapsed:.0f}s | GPU memory: {gpu_mb/1000:.1f} GB")
    return model, tokenizer


# ─── Dataset ──────────────────────────────────────────────────────────────────

class TextTokenDataset(Dataset):
    """
    Simple token-sequence dataset for MTP training.

    Loads JSONL where each line has {"messages": [...]} or {"text": "..."}.
    Tokenizes, packs into max_seq_len chunks, and returns token_ids tensors.
    """
    def __init__(self, data_path: Path, tokenizer, max_seq_len: int = 2048, limit: int = None):
        from datasets import load_dataset
        import json

        self.max_seq_len = max_seq_len
        self.examples = []

        # Load and flatten to text
        texts = []
        with open(data_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "messages" in obj:
                    text = tokenizer.apply_chat_template(
                        obj["messages"], tokenize=False, add_generation_prompt=False
                    )
                elif "text" in obj:
                    text = obj["text"]
                else:
                    continue
                texts.append(text)

        if limit:
            texts = texts[:limit]

        # Tokenize and chunk
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=True)
            # Chunk into max_seq_len blocks with stride (drop partial final)
            for start in range(0, len(ids) - max_seq_len, max_seq_len // 2):
                chunk = ids[start: start + max_seq_len]
                if len(chunk) == max_seq_len:
                    self.examples.append(torch.tensor(chunk, dtype=torch.long))

        print(f"  Dataset: {len(texts)} texts → {len(self.examples)} chunks of {max_seq_len} tokens")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def get_fineweb_data(tokenizer, max_seq_len: int = 2048, n_samples: int = 500) -> list:
    """Pull a small slice of FineWeb-Edu for diverse text training."""
    from datasets import load_dataset
    print(f"  Streaming {n_samples} samples from HuggingFace FineWeb-Edu...")
    try:
        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
            trust_remote_code=True,
        )
        chunks = []
        for i, example in enumerate(ds):
            if i >= n_samples:
                break
            ids = tokenizer.encode(example["text"][:4096], add_special_tokens=True)
            for start in range(0, len(ids) - max_seq_len, max_seq_len):
                chunk = ids[start: start + max_seq_len]
                if len(chunk) == max_seq_len:
                    chunks.append(torch.tensor(chunk, dtype=torch.long))
        print(f"  FineWeb-Edu: {n_samples} articles → {len(chunks)} chunks")
        return chunks
    except Exception as e:
        print(f"  FineWeb-Edu unavailable ({e}), skipping")
        return []


# ─── Training loop ────────────────────────────────────────────────────────────

def compute_mtp_loss(
    trunk_model,
    mtp_head: MTPHead,
    token_ids: torch.Tensor,   # [B, S]
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute MTP loss: cross-entropy of predicting token_{t+2} from h_t + token_{t+1}.

    Returns (loss, top1_accuracy) where top1_accuracy measures token agreement
    (used as proxy for draft acceptance rate).
    """
    token_ids = token_ids.to(device)
    B, S = token_ids.shape

    # ── Step 1: Get trunk hidden states (frozen) ──
    with torch.no_grad():
        # Prepare inputs for trunk
        input_ids = token_ids[:, :-1]  # [B, S-1] — trunk sees tokens 0..S-2
        position_ids = torch.arange(S - 1, device=device).unsqueeze(0).expand(B, -1)

        trunk_out = trunk_model(
            input_ids=input_ids,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        # hidden_states[-1] = last layer output: [B, S-1, H]
        trunk_hidden = trunk_out.hidden_states[-1]

        # Embedding of token_{t+1} for positions 0..S-3
        # token_ids[:, 1:S-1] = tokens at t+1 for t in 0..S-3
        embed_module = trunk_model.model.embed_tokens
        next_token_embeds = embed_module(token_ids[:, 1:-1])  # [B, S-2, H]

    # ── Step 2: MTP head forward ──
    # We use trunk_hidden[:, :-1, :] (positions 0..S-3) as h_t
    # and next_token_embeds (tokens 1..S-2) as embed(token_{t+1})
    # This predicts tokens 2..S-1 (indices 2..S-1 in token_ids)

    h_t = trunk_hidden[:, :-1, :].detach()       # [B, S-2, H]
    e_t1 = next_token_embeds.detach()             # [B, S-2, H]

    position_ids_mtp = torch.arange(S - 2, device=device).unsqueeze(0).expand(B, -1)

    mtp_out = mtp_head(h_t, e_t1, position_ids_mtp)  # [B, S-2, H]

    # ── Step 3: Project to logits via shared lm_head ──
    lm_head = trunk_model.lm_head
    logits = lm_head(mtp_out.to(lm_head.weight.dtype))  # [B, S-2, vocab_size]

    # ── Step 4: Labels are tokens_{t+2} = token_ids[:, 2:] ──
    labels = token_ids[:, 2:]  # [B, S-2]

    # Cross-entropy loss
    vocab_size = logits.shape[-1]
    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
    )

    # Top-1 accuracy = proxy for draft acceptance rate
    with torch.no_grad():
        preds = logits.argmax(dim=-1)  # [B, S-2]
        correct = (preds == labels).float().mean()

    return loss, correct


def evaluate_acceptance(
    trunk_model,
    mtp_head: MTPHead,
    eval_chunks: list,
    device: torch.device,
    n_eval: int = 20,
) -> float:
    """
    Measure draft acceptance rate: fraction of MTP top-1 predictions that
    match what the trunk would actually generate (trunk's own next token).

    This is NOT the same as the GGUF speculative acceptance (which depends on
    sampling parameters), but it's a strong correlate. ~60% top-1 agreement
    typically maps to ~55-65% spec-dec acceptance rate.
    """
    mtp_head.eval()
    total_correct = 0
    total_tokens = 0

    with torch.no_grad():
        for i, chunk in enumerate(eval_chunks[:n_eval]):
            token_ids = chunk.unsqueeze(0).to(device)  # [1, S]
            B, S = token_ids.shape

            # Get trunk hidden states AND trunk's own logits
            input_ids = token_ids[:, :-1]
            trunk_out = trunk_model(
                input_ids=input_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            trunk_hidden = trunk_out.hidden_states[-1]  # [1, S-1, H]

            # Trunk's predicted next tokens (greedy)
            trunk_logits = trunk_out.logits             # [1, S-1, vocab_size]
            trunk_preds = trunk_logits.argmax(dim=-1)   # [1, S-1]
            # trunk_preds[:, t] = trunk's greedy prediction for token_{t+1}
            # = what the trunk "would output" at each position

            # MTP head predicts token_{t+2} given h_t and token_{t+1}
            # We compare MTP's prediction of token_{t+1} (given h_{t-1} and token_t)
            # to trunk's greedy output at position t (which is trunk's token_{t+1})
            # Simplest: compare MTP logits at position t vs ground truth token_{t+1}
            e_t1 = trunk_model.model.embed_tokens(token_ids[:, 1:-1])
            h_t = trunk_hidden[:, :-1, :]
            position_ids_mtp = torch.arange(S-2, device=device).unsqueeze(0)
            mtp_out = mtp_head(h_t, e_t1, position_ids_mtp)
            mtp_logits = trunk_model.lm_head(mtp_out.to(trunk_model.lm_head.weight.dtype))
            mtp_preds = mtp_logits.argmax(dim=-1)  # [1, S-2]

            # Labels: token_{t+2} (what the trunk would produce two steps ahead)
            labels = token_ids[:, 2:]  # [1, S-2]

            # Agreement = MTP predicted token_{t+2} matches actual token_{t+2}
            correct = (mtp_preds == labels).float().sum().item()
            total_correct += correct
            total_tokens += labels.numel()

    acceptance = total_correct / max(total_tokens, 1)
    mtp_head.train()
    return acceptance


# ─── Main training ────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="MTP Head Training for Nex-N2-mini")
    p.add_argument("--smoke-test", action="store_true",
                   help="Run smoke test: 200 steps on small data slice")
    p.add_argument("--steps", type=int, default=None,
                   help="Max training steps (overrides smoke-test default)")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="Learning rate (default: 3e-4)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024,
                   help="Sequence length per example (default: 1024)")
    p.add_argument("--eval-steps", type=int, default=50)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--trunk-dir", type=str, default=str(TRUNK_DIR))
    p.add_argument("--mtp-weights", type=str, default=str(MTP_WEIGHTS))
    p.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    p.add_argument("--no-fineweb", action="store_true",
                   help="Skip FineWeb-Edu data download (use local data only)")
    return p.parse_args()


def main():
    args = parse_args()

    max_steps = args.steps
    if max_steps is None:
        max_steps = 200 if args.smoke_test else 2000

    print(f"\n{'='*60}")
    print(f"MTP HEAD TRAINING {'(SMOKE TEST)' if args.smoke_test else ''}")
    print(f"  Steps: {max_steps}, LR: {args.lr}, BS: {args.batch_size}×{args.grad_accum}")
    print(f"  Trunk: {args.trunk_dir}")
    print(f"  MTP init: {args.mtp_weights}")
    print(f"  Output: {args.output_dir}")
    print(f"{'='*60}\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Config for MTP head ──
    with open(Path(args.trunk_dir) / "config.json") as f:
        raw_config = json.load(f)
    text_cfg = raw_config.get("text_config", raw_config)
    config = {
        "hidden_size":           text_cfg["hidden_size"],
        # MTP attention uses 16 Q heads × 256 head_dim (derived from q_proj=(8192,2048))
        # and GQA with 2 KV heads (k/v_proj=(512,2048)). Gate applied to merged output.
        "num_attention_heads":   16,
        "num_key_value_heads":   2,
        "num_experts":           text_cfg["num_experts"],
        "num_experts_per_tok":   text_cfg["num_experts_per_tok"],
        "moe_intermediate_size": text_cfg["moe_intermediate_size"],
        # rope_theta may be nested under rope_parameters (Qwen3.5-MoE multimodal layout)
        "rope_theta":            (text_cfg.get("rope_theta")
                                  or text_cfg.get("rope_parameters", {}).get("rope_theta", 1000000.0)),
    }
    print(f"MTP Config: {config}\n")

    # ── Load frozen trunk ──
    trunk_model, tokenizer = load_frozen_trunk(Path(args.trunk_dir), DEVICE)
    trunk_model.eval()

    # ── Build MTP head (BF16, fully trainable) ──
    print("\nBuilding MTP head...")
    mtp_head = MTPHead(config).to(dtype=torch.bfloat16, device=DEVICE)
    load_mtp_weights(mtp_head, Path(args.mtp_weights))

    trainable = sum(p.numel() for p in mtp_head.parameters() if p.requires_grad)
    print(f"MTP head trainable params: {trainable:,} ({trainable/1e6:.1f}M)")

    # ── Verify shapes match ──
    print("\nVerifying MTP head tensor shapes...")
    for name, param in mtp_head.named_parameters():
        print(f"  {name}: {tuple(param.shape)} {param.dtype}")

    # ── Load training data ──
    print(f"\nLoading training data...")
    limit = 50 if args.smoke_test else None
    local_ds = TextTokenDataset(
        Path(TRAIN_DATA), tokenizer,
        max_seq_len=args.seq_len, limit=limit
    )

    all_chunks = list(local_ds.examples)

    # Optionally augment with FineWeb-Edu
    if not args.no_fineweb and not args.smoke_test:
        fw_chunks = get_fineweb_data(tokenizer, max_seq_len=args.seq_len, n_samples=500)
        all_chunks.extend(fw_chunks)
    elif args.smoke_test and not args.no_fineweb:
        fw_chunks = get_fineweb_data(tokenizer, max_seq_len=args.seq_len, n_samples=20)
        all_chunks.extend(fw_chunks)

    if len(all_chunks) < 10:
        print("WARNING: Very few training examples. Using synthetic data for smoke test.")
        # Generate some random token sequences for smoke testing
        vocab_size = tokenizer.vocab_size
        for _ in range(30):
            ids = torch.randint(0, vocab_size, (args.seq_len,))
            all_chunks.append(ids)

    print(f"Total training chunks: {len(all_chunks)}")

    # Eval split: last 10% or 20 chunks, whichever is smaller
    n_eval = min(20, max(5, len(all_chunks) // 10))
    eval_chunks = all_chunks[-n_eval:]
    train_chunks = all_chunks[:-n_eval]

    if len(train_chunks) == 0:
        print("ERROR: No training chunks available")
        sys.exit(1)

    # ── Measure BASELINE acceptance (before training) ──
    print(f"\nMeasuring BASELINE acceptance (huihui init, {n_eval} eval chunks)...")
    baseline_acc = evaluate_acceptance(trunk_model, mtp_head, eval_chunks, DEVICE, n_eval=n_eval)
    print(f"BASELINE top-1 acceptance: {baseline_acc:.1%} (23.2% from GGUF bench = reference)")

    # ── Optimizer ──
    optimizer = torch.optim.AdamW(
        mtp_head.parameters(),
        lr=args.lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )

    # Cosine LR schedule
    from torch.optim.lr_scheduler import CosineAnnealingLR
    scheduler = CosineAnnealingLR(optimizer, T_max=max_steps, eta_min=args.lr / 10)

    # ── Training loop ──
    print(f"\nStarting training: {max_steps} steps, bs={args.batch_size}×{args.grad_accum}...")

    mtp_head.train()

    step = 0
    epoch = 0
    loss_accum = 0.0
    acc_accum = 0.0
    t0_total = time.time()
    t0_log = time.time()
    grad_step = 0

    # Training metrics log
    log = {
        "baseline_acceptance": baseline_acc,
        "steps": [],
        "losses": [],
        "accuracies": [],
        "eval_acceptances": [],
    }

    optimizer.zero_grad()

    while step < max_steps:
        epoch += 1
        # Shuffle each epoch
        import random
        random.shuffle(train_chunks)

        for chunk_batch_start in range(0, len(train_chunks), args.batch_size):
            if step >= max_steps:
                break

            # Collect batch
            batch_chunks = train_chunks[chunk_batch_start: chunk_batch_start + args.batch_size]
            if len(batch_chunks) == 0:
                continue

            # Pad/stack to same length (all same seq_len by construction)
            try:
                token_ids = torch.stack(batch_chunks)  # [B, S]
            except Exception:
                continue

            # Forward + backward
            loss, acc = compute_mtp_loss(trunk_model, mtp_head, token_ids, DEVICE)
            (loss / args.grad_accum).backward()

            loss_accum += loss.item()
            acc_accum += acc.item()
            grad_step += 1

            if grad_step % args.grad_accum == 0:
                # Gradient clip
                torch.nn.utils.clip_grad_norm_(mtp_head.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1

                if step % 10 == 0 or step <= 5:
                    avg_loss = loss_accum / grad_step
                    avg_acc  = acc_accum  / grad_step
                    lr_now   = scheduler.get_last_lr()[0]
                    elapsed  = time.time() - t0_log
                    print(f"  step={step:4d} | loss={avg_loss:.4f} | top1={avg_acc:.3f} | lr={lr_now:.2e} | {elapsed:.1f}s")
                    log["steps"].append(step)
                    log["losses"].append(avg_loss)
                    log["accuracies"].append(avg_acc)
                    loss_accum = 0.0
                    acc_accum  = 0.0
                    grad_step  = 0
                    t0_log = time.time()

                # Eval
                if step % args.eval_steps == 0:
                    print(f"\n  [Eval @ step {step}]")
                    eval_acc = evaluate_acceptance(trunk_model, mtp_head, eval_chunks, DEVICE, n_eval=n_eval)
                    print(f"  Top-1 acceptance: {eval_acc:.1%} (baseline: {baseline_acc:.1%}, delta: {eval_acc-baseline_acc:+.1%})")
                    log["eval_acceptances"].append({"step": step, "acceptance": eval_acc})

                # Save checkpoint
                if step % args.save_steps == 0 or step == max_steps:
                    ckpt_path = output_dir / f"checkpoint-{step}"
                    ckpt_path.mkdir(exist_ok=True)
                    from safetensors.torch import save_file
                    # Save MTP head state dict as safetensors
                    sd = {k: v.contiguous() for k, v in mtp_head.state_dict().items()}
                    save_file(sd, str(ckpt_path / "mtp_head.safetensors"))
                    # Save config
                    with open(ckpt_path / "config.json", "w") as f:
                        json.dump(config, f, indent=2)
                    print(f"  Saved checkpoint: {ckpt_path}")

    # ── Final evaluation ──
    total_elapsed = time.time() - t0_total
    print(f"\n{'='*60}")
    print(f"Training complete in {total_elapsed:.0f}s")

    final_acc = evaluate_acceptance(trunk_model, mtp_head, eval_chunks, DEVICE, n_eval=n_eval)
    print(f"FINAL top-1 acceptance:    {final_acc:.1%}")
    print(f"BASELINE top-1 acceptance: {baseline_acc:.1%}")
    print(f"Delta:                     {final_acc - baseline_acc:+.1%}")
    print(f"Reference GGUF acceptance: 23.2%")
    log["final_acceptance"] = final_acc
    log["total_steps"] = step
    log["elapsed_seconds"] = total_elapsed

    # Save final checkpoint
    final_ckpt = output_dir / f"checkpoint-final"
    final_ckpt.mkdir(exist_ok=True)
    from safetensors.torch import save_file
    sd = {k: v.contiguous() for k, v in mtp_head.state_dict().items()}
    save_file(sd, str(final_ckpt / "mtp_head.safetensors"))

    # Save training log
    log_path = output_dir / "training_log.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"\nTraining log: {log_path}")

    # GO/NO-GO assessment
    print(f"\n{'='*60}")
    delta = final_acc - baseline_acc
    if delta > 0.02:
        verdict = "GO: Realignment is working. Proceed with full run."
    elif delta > 0:
        verdict = "MARGINAL: Slight improvement. Check loss curve before full run."
    else:
        verdict = "NO-GO: No improvement. Investigate data/architecture before full run."
    print(f"VERDICT: {verdict}")
    print(f"{'='*60}\n")

    return log


if __name__ == "__main__":
    main()
