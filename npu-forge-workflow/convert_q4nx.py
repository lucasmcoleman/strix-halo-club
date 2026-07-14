"""
convert_q4nx.py — Drop this into the root of FLM_Q4NX_Converter and run from there.

Usage (from FLM_Q4NX_Converter repo root):
    python convert_q4nx.py <input.Q4_K_M.gguf> <output_dir_name> [--family <family>]

Arguments:
    input_gguf    : Path to the Q4_K_M GGUF file (MUST be Q4_K_M — not Q8_0, not f16)
    output_dir    : Name of the output directory (e.g. "MyModel-8B-NPU2")
                    Created in the same directory as this script by default.
    --family      : Override architecture autodetect. Use if you get a KeyError or wrong config.
                    Valid values: llama3, qwen2, qwen3, gemma3, phi4, qwen3.5 ...
                    Check configs/ directory for all available families.
    --output-root : Where to create <output_dir>. Default: current directory.
    --verbose     : Print extra debug info from the converter.

IMPORTANT NOTES:
    1. Run from the FLM_Q4NX_Converter repo ROOT (not a subdir). The converter
       loads config files via relative paths like 'configs/qwen2.json'.
    2. This script calls the Python module API — NOT convert.py — because
       convert.py has a hardcoded sys.argv override bug at HEAD.
    3. Q4_K_M ONLY. The converter rejects f16 GGUF for llama architectures
       ("not enough values to unpack") and Q8_0 produces garbage on the NPU.
    4. Works on both Linux and Windows (no OS-specific code in the converter).

After conversion, the output_dir contains:
    model.q4nx          — quantized NPU weights
    config.json         — HF config + FLM addr_* memory layout fields
    tokenizer.json      — tokenizer
    tokenizer_config.json

On Windows: run  flm register --path <output_dir>  (or use npu-forge's register-admin.bat)
On Linux:   run  sudo python3 register_flm_model.py <slug> <output_dir>
                 (register_flm_model.py is in the npu-forge-workflow dir)
"""

import argparse
import os
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Convert Q4_K_M GGUF → Q4NX for AMD XDNA NPU via FLM_Q4NX_Converter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input_gguf", help="Path to Q4_K_M GGUF file")
    parser.add_argument("output_dir", help="Output directory name (e.g. MyModel-NPU2)")
    parser.add_argument("--family", default="", help="Force architecture family (default: autodetect)")
    parser.add_argument("--output-root", default=".", help="Root dir for output (default: .)")
    parser.add_argument("--verbose", action="store_true", help="Extra verbosity")
    args = parser.parse_args()

    # ── Validate we're running from the right place ─────────────────────────
    script_dir = Path(__file__).parent.resolve()
    cwd = Path.cwd().resolve()
    q4nx_module = cwd / "q4nx"
    configs_dir = cwd / "configs"

    if not q4nx_module.exists():
        print(f"[FAIL] 'q4nx/' module not found in current directory: {cwd}", file=sys.stderr)
        print("       Run this script from the FLM_Q4NX_Converter repo root.", file=sys.stderr)
        print(f"       e.g.  cd /path/to/FLM_Q4NX_Converter && python {__file__}", file=sys.stderr)
        sys.exit(1)

    if not configs_dir.exists():
        print(f"[FAIL] 'configs/' not found in current directory: {cwd}", file=sys.stderr)
        sys.exit(1)

    # ── Validate input ───────────────────────────────────────────────────────
    gguf_path = Path(args.input_gguf).resolve()
    if not gguf_path.exists():
        print(f"[FAIL] Input GGUF not found: {gguf_path}", file=sys.stderr)
        sys.exit(1)

    # Quant check: filename should contain Q4_K_M
    if "Q4_K_M" not in gguf_path.name and "q4_k_m" not in gguf_path.name.lower():
        print(f"[WARN] Filename doesn't contain 'Q4_K_M': {gguf_path.name}", file=sys.stderr)
        print("       The converter only works correctly with Q4_K_M quantization.", file=sys.stderr)
        print("       f16 → 'not enough values to unpack'; Q8_0 → garbage output on NPU.", file=sys.stderr)
        confirm = input("       Continue anyway? [y/N] ").strip().lower()
        if confirm != "y":
            sys.exit(1)

    # ── Prepare output dir ───────────────────────────────────────────────────
    output_root = Path(args.output_root).resolve()
    output_dir = output_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Input GGUF  : {gguf_path} ({gguf_path.stat().st_size / 1e9:.2f} GB)")
    print(f"[INFO] Output dir  : {output_dir}")
    print(f"[INFO] Family hint : '{args.family}' (empty = autodetect)")
    print(f"[INFO] CWD         : {cwd}")
    print()

    # ── Import from local q4nx module (must be CWD) ─────────────────────────
    sys.path.insert(0, str(cwd))
    try:
        from q4nx import create_converter
    except ImportError as e:
        print(f"[FAIL] Cannot import q4nx: {e}", file=sys.stderr)
        print("       Ensure you've set up the venv: source venv/bin/activate (or activate.sh)",
              file=sys.stderr)
        sys.exit(1)

    # ── Run conversion ───────────────────────────────────────────────────────
    print("[INFO] Creating converter...")
    t0 = time.time()
    try:
        model = create_converter(str(gguf_path), args.family)
    except Exception as e:
        print(f"[FAIL] create_converter error: {e}", file=sys.stderr)
        if "KeyError" in str(type(e)) or "not found" in str(e).lower():
            print(f"       Architecture may not be supported. Check configs/ for available families.", file=sys.stderr)
            print(f"       Try: --family llama3  (or qwen2, gemma3, phi4, qwen3, qwen3.5 ...)", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Converter created in {time.time()-t0:.1f}s")
    print("[INFO] Running convert(weights_type='language') ...")
    t1 = time.time()
    try:
        model.convert(q4nx_path=str(output_dir), weights_type="language")
    except Exception as e:
        print(f"[FAIL] convert() error: {e}", file=sys.stderr)
        raise

    elapsed = time.time() - t1
    print(f"\n[OK]  Conversion completed in {elapsed:.1f}s")

    # ── Verify output ────────────────────────────────────────────────────────
    expected = ["model.q4nx", "config.json", "tokenizer.json", "tokenizer_config.json"]
    missing = [f for f in expected if not (output_dir / f).exists()]
    if missing:
        print(f"[WARN] Some expected output files are missing: {missing}", file=sys.stderr)
    else:
        q4nx_size = (output_dir / "model.q4nx").stat().st_size
        print(f"[OK]  model.q4nx: {q4nx_size / 1e9:.2f} GB")
        print(f"[OK]  All expected files present in: {output_dir}")

    print()
    print("=" * 60)
    print("NEXT STEPS:")
    print()
    print("On Windows:")
    print(f"  flm register --path \"{output_dir}\"")
    print(f"  flm list")
    print(f"  flm run {args.output_dir.lower().replace('-npu2', '')}:default")
    print()
    print("On Linux (after scp-ing the output_dir back):")
    print(f"  scp -r \"{output_dir}\" user@linux-box:~/.config/flm/models/")
    print(f"  sudo python3 npu-forge-workflow/register_flm_model.py \\")
    print(f"    {args.output_dir.lower()} ~/.config/flm/models/{args.output_dir}")
    print(f"  flm list")
    print("=" * 60)


if __name__ == "__main__":
    main()
