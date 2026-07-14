#!/usr/bin/env python3
"""
Patch the existing Nex-N2-mini-mtp-BF16.gguf by replacing the blk.40.*
tensor data with tensors from our trained mtp_head.safetensors.

The trained head uses short keys (no 'mtp.' prefix):
  eh_proj.weight              -> blk.40.nextn.eh_proj.weight  (BF16)
  enorm.weight                -> blk.40.nextn.enorm.weight    (F32 in GGUF)
  hnorm.weight                -> blk.40.nextn.hnorm.weight    (F32 in GGUF)
  norm.weight                 -> blk.40.nextn.shared_head_norm.weight (F32 in GGUF)
  layers.0.input_layernorm.weight   -> blk.40.attn_norm.weight (F32 in GGUF)
  layers.0.post_attention_layernorm.weight -> blk.40.post_attention_norm.weight (F32 in GGUF)
  layers.0.self_attn.q_proj.weight  -> blk.40.attn_q.weight (BF16)
  ... etc.

GGUF expert stacking: GGUF stores [out, in, n_experts] but numpy reverses dims
  → numpy shape (n_experts, in, out) for up/gate and (n_experts, out, in) for down.
  Actually from gguf_reader: np_dims = tuple(reversed(dims)) so:
  GGUF dims [512, 2048, 256] → numpy (256, 2048, 512)
  Trained down_proj.weight shape: [2048, 512] → stack → (256, 2048, 512) ✓
  GGUF dims [2048, 512, 256] → numpy (256, 512, 2048)
  Trained up_proj/gate_proj.weight shape: [512, 2048] → stack → (256, 512, 2048) ✓
"""

import sys
import os
import struct
import json
import shutil
import numpy as np

# Add gguf-py to path
import os
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, 'engines/rocmfp4-llama-src/gguf-py'))
from gguf import GGUFReader, GGMLQuantizationType

TRAINED_HEAD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints/checkpoint-3000/mtp_head.safetensors')
SOURCE_GGUF  = '/server/ai/models/nex-agi/Nex-N2-mini-GGUF/Nex-N2-mini-mtp-BF16.gguf'
OUTPUT_GGUF  = '/server/ai/models/nex-agi/Nex-N2-mini-GGUF/Nex-N2-mini-TRAINEDmtp-BF16.gguf'

N_EXPERTS = 256

# Mapping: trained-head key -> GGUF tensor name
SCALAR_MAP = {
    'eh_proj.weight':                    'blk.40.nextn.eh_proj.weight',
    'enorm.weight':                      'blk.40.nextn.enorm.weight',
    'hnorm.weight':                      'blk.40.nextn.hnorm.weight',
    'norm.weight':                       'blk.40.nextn.shared_head_norm.weight',
    'layers.0.input_layernorm.weight':   'blk.40.attn_norm.weight',
    'layers.0.post_attention_layernorm.weight': 'blk.40.post_attention_norm.weight',
    'layers.0.self_attn.q_proj.weight':  'blk.40.attn_q.weight',
    'layers.0.self_attn.k_proj.weight':  'blk.40.attn_k.weight',
    'layers.0.self_attn.v_proj.weight':  'blk.40.attn_v.weight',
    'layers.0.self_attn.o_proj.weight':  'blk.40.attn_output.weight',
    'layers.0.self_attn.q_norm.weight':  'blk.40.attn_q_norm.weight',
    'layers.0.self_attn.k_norm.weight':  'blk.40.attn_k_norm.weight',
    'layers.0.mlp.gate.weight':          'blk.40.ffn_gate_inp.weight',
    'layers.0.mlp.shared_expert.up_proj.weight':   'blk.40.ffn_up_shexp.weight',
    'layers.0.mlp.shared_expert.gate_proj.weight': 'blk.40.ffn_gate_shexp.weight',
    'layers.0.mlp.shared_expert.down_proj.weight': 'blk.40.ffn_down_shexp.weight',
    'layers.0.mlp.shared_expert_gate.weight':      'blk.40.ffn_gate_inp_shexp.weight',
}

# Expert stacked tensors
EXPERT_STACKED = {
    'up_proj':   'blk.40.ffn_up_exps.weight',
    'gate_proj': 'blk.40.ffn_gate_exps.weight',
    'down_proj': 'blk.40.ffn_down_exps.weight',
}


def read_safetensors_meta(path):
    """Read safetensors file header, return {key: {dtype, shape, data_start, data_end}}"""
    with open(path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header_bytes = f.read(header_len)
        header = json.loads(header_bytes.decode('utf-8'))
    data_start_base = 8 + header_len
    tensors = {}
    for k, v in header.items():
        if k == '__metadata__':
            continue
        tensors[k] = {
            'dtype': v['dtype'],
            'shape': v['shape'],
            'data_start': data_start_base + v['data_offsets'][0],
            'data_end':   data_start_base + v['data_offsets'][1],
        }
    return tensors


def load_tensor_bytes(path, meta, target_dtype_str):
    """
    Load raw bytes from safetensors and convert to target dtype.
    target_dtype_str: 'BF16', 'F32', 'F16'
    Returns bytes.
    """
    src_dtype = meta['dtype']  # 'BF16', 'F32', 'F16'

    with open(path, 'rb') as f:
        f.seek(meta['data_start'])
        n_raw = meta['data_end'] - meta['data_start']
        raw = f.read(n_raw)

    # If same dtype, return as-is
    if src_dtype == target_dtype_str:
        return raw

    # Convert: first decode source
    if src_dtype == 'BF16':
        # BF16: 2 bytes per elem, stored as raw uint16; convert via F32
        arr_u16 = np.frombuffer(raw, dtype=np.uint16)
        arr_f32 = (arr_u16.astype(np.uint32) << 16).view(np.float32).copy()
        src_arr = arr_f32  # working in float32
    elif src_dtype == 'F32':
        src_arr = np.frombuffer(raw, dtype=np.float32).copy()
    elif src_dtype == 'F16':
        src_arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    else:
        raise ValueError(f"Unsupported source dtype: {src_dtype}")

    # Convert to target
    if target_dtype_str == 'F32':
        return src_arr.astype(np.float32).tobytes()
    elif target_dtype_str == 'F16':
        return src_arr.astype(np.float16).tobytes()
    elif target_dtype_str == 'BF16':
        # F32 -> BF16: take upper 2 bytes of each F32
        f32_view = src_arr.view(np.uint32)
        bf16_u16 = (f32_view >> 16).astype(np.uint16)
        return bf16_u16.tobytes()
    else:
        raise ValueError(f"Unsupported target dtype: {target_dtype_str}")


def gguf_type_to_str(t):
    """Map GGMLQuantizationType to dtype string."""
    if t == GGMLQuantizationType.F32:
        return 'F32'
    elif t == GGMLQuantizationType.F16:
        return 'F16'
    elif t == GGMLQuantizationType.BF16:
        return 'BF16'
    else:
        return str(t)


def main():
    print(f"Source GGUF : {SOURCE_GGUF}")
    print(f"Trained head: {TRAINED_HEAD}")
    print(f"Output GGUF : {OUTPUT_GGUF}")

    # Step 1: Copy source GGUF
    if os.path.exists(OUTPUT_GGUF):
        print("Output already exists, removing...")
        os.remove(OUTPUT_GGUF)

    print("Copying source GGUF...")
    shutil.copy2(SOURCE_GGUF, OUTPUT_GGUF)
    print("Copy done.")

    # Step 2: Read trained head metadata
    print("Reading trained head metadata...")
    st_meta = read_safetensors_meta(TRAINED_HEAD)
    print(f"  {len(st_meta)} tensors in trained head")

    # Step 3: Open patched GGUF in r+ mode for in-place editing
    print("Opening output GGUF r+ for patching...")
    reader = GGUFReader(OUTPUT_GGUF, mode='r+')

    gguf_tensors = {t.name: t for t in reader.tensors}
    blk40 = {k: v for k, v in gguf_tensors.items() if k.startswith('blk.40.')}
    print(f"  GGUF: {len(gguf_tensors)} total tensors, {len(blk40)} blk.40.* tensors")

    patched = 0

    # Step 4: Patch scalar tensors
    print("\n--- Patching scalar tensors ---")
    for st_key, gguf_name in SCALAR_MAP.items():
        if st_key not in st_meta:
            print(f"  MISSING trained head: {st_key}")
            continue
        if gguf_name not in gguf_tensors:
            print(f"  MISSING GGUF: {gguf_name}")
            continue

        gguf_t = gguf_tensors[gguf_name]
        target_dtype = gguf_type_to_str(gguf_t.tensor_type)

        new_bytes = load_tensor_bytes(TRAINED_HEAD, st_meta[st_key], target_dtype)

        if len(new_bytes) != gguf_t.n_bytes:
            src_shape = st_meta[st_key]['shape']
            gguf_shape = list(gguf_t.shape)
            print(f"  SIZE MISMATCH {gguf_name}: new={len(new_bytes)} gguf={gguf_t.n_bytes}")
            print(f"    trained shape: {src_shape}  gguf shape: {gguf_shape}")
            continue

        offset = gguf_t.data_offset
        reader.data[offset:offset + len(new_bytes)] = np.frombuffer(new_bytes, dtype=np.uint8)
        print(f"  OK  {gguf_name}  [{target_dtype}] {len(new_bytes)} bytes")
        patched += 1

    # Step 5: Patch expert stacked tensors
    print("\n--- Patching expert stacked tensors ---")
    for proj_suffix, gguf_name in EXPERT_STACKED.items():
        if gguf_name not in gguf_tensors:
            print(f"  MISSING GGUF: {gguf_name}")
            continue

        gguf_t = gguf_tensors[gguf_name]
        target_dtype = gguf_type_to_str(gguf_t.tensor_type)

        # Load all experts in order and stack
        expert_arrays = []
        ok = True
        for i in range(N_EXPERTS):
            key = f'layers.0.mlp.experts.{i}.{proj_suffix}.weight'
            if key not in st_meta:
                print(f"  MISSING expert {i}: {key}")
                ok = False
                break
            raw_bytes = load_tensor_bytes(TRAINED_HEAD, st_meta[key], target_dtype)
            # shape from meta
            shape = st_meta[key]['shape']  # e.g. [2048, 512] for down_proj
            if target_dtype == 'F32':
                arr = np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape)
            elif target_dtype in ('F16', 'BF16'):
                arr = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
            expert_arrays.append(arr)

        if not ok:
            continue

        # Stack along axis 0: gives (256, shape[0], shape[1])
        stacked = np.stack(expert_arrays, axis=0)

        # GGUF numpy shape is reversed from dims list:
        # e.g. dims=[512,2048,256] → np_dims=(256,2048,512)
        # For down_proj: shape=[2048,512] → stacked=(256,2048,512) ✓
        # For up_proj:   shape=[512,2048] → stacked=(256,512,2048) ✓
        # Let's verify
        gguf_np_shape = tuple(reversed(gguf_t.shape.tolist()))
        if stacked.shape != gguf_np_shape:
            print(f"  SHAPE MISMATCH {gguf_name}: stacked={stacked.shape} expected={gguf_np_shape}")
            # Try contiguous reshape
            if np.prod(stacked.shape) == np.prod(gguf_np_shape):
                print(f"  Element count matches, trying reshape to {gguf_np_shape}...")
                stacked = stacked.reshape(gguf_np_shape)
            else:
                print(f"  Cannot fix, skipping.")
                continue

        stacked_bytes = stacked.tobytes()

        if len(stacked_bytes) != gguf_t.n_bytes:
            print(f"  BYTE MISMATCH {gguf_name}: {len(stacked_bytes)} vs {gguf_t.n_bytes}")
            continue

        offset = gguf_t.data_offset
        reader.data[offset:offset + len(stacked_bytes)] = np.frombuffer(stacked_bytes, dtype=np.uint8)
        print(f"  OK  {gguf_name}  [{target_dtype}] {len(stacked_bytes)} bytes, shape={stacked.shape}")
        patched += 1

    reader.data.flush()
    print(f"\n=== Done. Patched {patched} tensor groups. Output: {OUTPUT_GGUF} ===")

    # Sanity check: verify output GGUF is valid
    print("\nVerifying output GGUF...")
    reader2 = GGUFReader(OUTPUT_GGUF, mode='r')
    blk40_out = [t.name for t in reader2.tensors if t.name.startswith('blk.40.')]
    print(f"  blk.40.* tensors: {len(blk40_out)}")
    for name in sorted(blk40_out):
        t = [x for x in reader2.tensors if x.name == name][0]
        print(f"    {name}: n_bytes={t.n_bytes} type={gguf_type_to_str(t.tensor_type)}")


if __name__ == '__main__':
    main()
