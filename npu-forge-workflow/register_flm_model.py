#!/usr/bin/env python3
"""
register_flm_model.py — Add a custom Q4NX model to flm's model_list.json (Linux)

Usage:
    sudo python3 register_flm_model.py <MODEL_SLUG> <MODEL_DIR> [options]

    MODEL_SLUG   : identifier used in 'flm run' e.g. "my-qwen-finetune-npu2"
    MODEL_DIR    : path to the converted model dir containing model.q4nx + config.json

Options:
    --family     : llama3 | qwen2 | qwen3 | gemma3 | phi4  (default: autodetect from config.json)
    --variant    : variant name shown in flm list (default: "default")
    --param-size : e.g. "0.5B", "7B", "8B" (default: autodetect from config.json)
    --ctx        : default context length (default: 4096)
    --max-prefill: max prefill length (default: 2048)
    --model-list : path to model_list.json (default: /opt/fastflowlm/share/flm/model_list.json)
    --dry-run    : print what would be written, don't touch the file
    --remove     : remove the MODEL_SLUG entry instead of adding it

Examples:
    # Add a model
    sudo python3 register_flm_model.py my-qwen-0.5b-npu2 ~/.config/flm/models/my-qwen-0.5b-NPU2

    # Add with explicit options
    sudo python3 register_flm_model.py my-llama-8b ~/.config/flm/models/my-llama-8b-NPU2 \\
        --family llama3 --param-size 8B --ctx 8192 --max-prefill 4096

    # Remove a model entry
    sudo python3 register_flm_model.py my-old-model ~/.config/flm/models/old --remove
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

MODEL_LIST_DEFAULT = "/opt/fastflowlm/share/flm/model_list.json"

FAMILY_MAP = {
    # model_type → FLM family string
    "llama":   "llama3",
    "mistral": "llama3",
    "qwen2":   "qwen2",
    "qwen3":   "qwen3",
    "gemma":   "gemma3",
    "gemma2":  "gemma3",
    "gemma3":  "gemma3",
    "phi":     "phi4",
    "phi3":    "phi4",
    "phi4":    "phi4",
}


def detect_from_config(model_dir: Path):
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return None, None
    cfg = json.loads(cfg_path.read_text())
    model_type = cfg.get("model_type", "")
    family = FAMILY_MAP.get(model_type, model_type)

    # Estimate param size from hidden + num layers
    hidden = cfg.get("hidden_size", 0)
    num_layers = cfg.get("num_hidden_layers", 0)
    intermediate = cfg.get("intermediate_size", hidden * 4)
    num_heads = cfg.get("num_attention_heads", 1)
    vocab = cfg.get("vocab_size", 32000)
    # rough param count: embedding + (attn + ffn) * layers
    params = vocab * hidden * 2 + num_layers * (4 * hidden * hidden + 3 * hidden * intermediate)
    if params > 0:
        params_b = params / 1e9
        if params_b < 1:
            param_size = f"{params_b*1000:.0f}M"
        else:
            param_size = f"{params_b:.1f}B"
    else:
        param_size = "unknown"

    return family, param_size


def get_q4nx_size(model_dir: Path) -> int:
    q4nx = model_dir / "model.q4nx"
    if q4nx.exists():
        return q4nx.stat().st_size
    return 0


def build_entry(slug: str, model_dir: Path, variant: str, family: str,
                param_size: str, ctx: int, max_prefill: int) -> dict:
    q4nx_size = get_q4nx_size(model_dir)
    footprint_gb = round(q4nx_size / 1e9, 2) if q4nx_size else 0.0

    files = ["config.json", "model.q4nx", "tokenizer.json", "tokenizer_config.json"]
    actual_files = [f for f in files if (model_dir / f).exists()]
    if len(actual_files) < 2:
        print(f"[WARN] Only {len(actual_files)} of 4 expected files found in {model_dir}. "
              f"Missing: {set(files) - set(actual_files)}", file=sys.stderr)

    return {
        "name": model_dir.name,
        "url": "",
        "file_url": "",
        "modified_at": "2026-01-01T00:00:00Z",
        "size": q4nx_size,
        "flm_min_version": "0.9.32",
        "default_context_length": ctx,
        "max_prefill_len": max_prefill,
        "files": files,
        "details": {
            "family": family,
            "think": False,
            "parameter_size": param_size,
            "quantization_level": "Q4_0",
        },
        "label": [],
        "footprint": footprint_gb,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Register a custom Q4NX model with flm on Linux",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("slug", help="Model slug for 'flm run <slug>:<variant>'")
    parser.add_argument("model_dir", help="Path to converted model dir with model.q4nx")
    parser.add_argument("--family", default="", help="FLM family (autodetect if blank)")
    parser.add_argument("--variant", default="default", help="Variant key (default: 'default')")
    parser.add_argument("--param-size", default="", help="Parameter size string e.g. 7B")
    parser.add_argument("--ctx", type=int, default=4096, help="Default context length")
    parser.add_argument("--max-prefill", type=int, default=2048, help="Max prefill length")
    parser.add_argument("--model-list", default=MODEL_LIST_DEFAULT, help="Path to model_list.json")
    parser.add_argument("--dry-run", action="store_true", help="Print result without writing")
    parser.add_argument("--remove", action="store_true", help="Remove slug instead of adding")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    model_list_path = Path(args.model_list)

    # ── Validate inputs ──────────────────────────────────────────────────────
    if not model_list_path.exists():
        print(f"[FAIL] model_list.json not found: {model_list_path}", file=sys.stderr)
        print("       Is FastFlowLM installed? Expected at /opt/fastflowlm/share/flm/model_list.json",
              file=sys.stderr)
        sys.exit(1)

    if not args.remove and not model_dir.exists():
        print(f"[FAIL] Model dir not found: {model_dir}", file=sys.stderr)
        sys.exit(1)

    # ── Load model_list.json ─────────────────────────────────────────────────
    ml = json.loads(model_list_path.read_text())
    if "models" not in ml:
        print("[FAIL] model_list.json has no 'models' key — unexpected format", file=sys.stderr)
        sys.exit(1)

    # ── Remove mode ──────────────────────────────────────────────────────────
    if args.remove:
        if args.slug not in ml["models"]:
            print(f"[INFO] Slug '{args.slug}' not found in model_list.json — nothing to remove")
            sys.exit(0)
        del ml["models"][args.slug]
        print(f"[OK]  Removed '{args.slug}' from model_list.json")
        if not args.dry_run:
            _write(model_list_path, ml)
        return

    # ── Detect family + param size ───────────────────────────────────────────
    detected_family, detected_param_size = detect_from_config(model_dir)

    family = args.family or detected_family or "llama3"
    param_size = args.param_size or detected_param_size or "unknown"

    print(f"[INFO] slug={args.slug}  variant={args.variant}  family={family}  param_size={param_size}")
    print(f"[INFO] model_dir={model_dir}")
    print(f"[INFO] model_list={model_list_path}")

    # ── Build entry ──────────────────────────────────────────────────────────
    entry = build_entry(
        slug=args.slug,
        model_dir=model_dir,
        variant=args.variant,
        family=family,
        param_size=param_size,
        ctx=args.ctx,
        max_prefill=args.max_prefill,
    )

    # Warn if overwriting
    if args.slug in ml["models"]:
        existing = ml["models"][args.slug]
        if args.variant in existing:
            print(f"[WARN] Overwriting existing entry for {args.slug}:{args.variant}")

    if args.slug not in ml["models"]:
        ml["models"][args.slug] = {}
    ml["models"][args.slug][args.variant] = entry

    print()
    print("Entry that will be written:")
    print(json.dumps({args.slug: {args.variant: entry}}, indent=2))

    if args.dry_run:
        print("\n[DRY-RUN] Not writing. Remove --dry-run to apply.")
        return

    # ── Backup + write ───────────────────────────────────────────────────────
    _write(model_list_path, ml)
    print(f"\n[OK]  model_list.json updated. Run: flm list")
    print(f"      Then: flm run {args.slug}:{args.variant}")


def _write(path: Path, data: dict):
    backup = path.with_suffix(f".json.bak.{int(time.time())}")
    shutil.copy2(path, backup)
    print(f"[INFO] Backup: {backup}")

    # Write atomically via temp file
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.rename(path)
    print(f"[OK]  Written: {path}")


if __name__ == "__main__":
    main()
