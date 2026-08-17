#!/usr/bin/env python3
"""sampler_lib.py — sampler.conf declaration/consistency helper.

Shared by scripts/verify.sh (the per-recipe gate, Part 2b of sampler-audit
2026-08-17) and scripts/check_sampler_drift.sh (the weekly drift check,
Part 2c). Kept in one file so both call sites agree on what "consistent"
means. Stdlib only — no extra deps to install on the host or in the
verify.sh call path.

Subcommands:
  check <model_dir>   Consistency check: does sampler.conf's declaration match
                       the flags actually passed by the serve script(s) in
                       that directory? Exit 0 = consistent (or exempt via
                       SAMPLER_MODE), exit 1 = FAIL. Prints one summary line.
  drift <model_dir>    Fetch SAMPLER_SOURCE_URL, hash the sampling-recommendation
                       region, compare against SAMPLER_CARD_HASH in the conf
                       (writing it in on first run). Exit 0 = no drift,
                       1 = drift or fetch failure. Also re-runs `check`.
"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

SAMPLER_KEYS = {
    "SAMPLER_TEMP": "--temp",
    "SAMPLER_TOP_P": "--top-p",
    "SAMPLER_TOP_K": "--top-k",
    "SAMPLER_MIN_P": "--min-p",
    "SAMPLER_PRESENCE": "--presence-penalty",
    "SAMPLER_REPEAT": "--repeat-penalty",
}

# Files in a model dir that can plausibly carry launch flags. Anything else
# (README.md, *.log*, results/, __pycache__/, .local.env host overrides) is
# excluded — .local.env only overrides binary paths/ports on this repo's
# convention, never sampler flags.
SCRIPT_GLOBS = ("*.sh", "*.py", "*.yml", "*.yaml", "*.conf")


def parse_conf(path: Path) -> dict:
    d = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        d[k.strip()] = v
    return d


def script_files(model_dir: Path):
    out = []
    for pat in SCRIPT_GLOBS:
        out.extend(sorted(model_dir.glob(pat)))
    return [f for f in out if f.name != "sampler.conf"]


def tokenize(text: str):
    """Split into flag/value tokens, tolerant of bash ('--temp 1.0'), YAML
    list style ('- --temp' / '- "1.0"'), and Python list-literal style
    ('"--temp", "0.7",') — all three appear across this repo's serve
    scripts/compose overlays/the nex shim."""
    cleaned = text.replace(",", " ")
    tokens = []
    for raw in cleaned.split():
        t = raw.strip("\"'()[]")
        if t == "" or t == "-":
            continue
        tokens.append(t)
    return tokens


def values_equal(declared: str, found: str) -> bool:
    if declared == found:
        return True
    try:
        return float(declared) == float(found)
    except ValueError:
        return False


def flag_present(tokens, flag: str, value: str) -> bool:
    for i, t in enumerate(tokens):
        if t == flag and i + 1 < len(tokens):
            if values_equal(value, tokens[i + 1]):
                return True
    return False


def check(model_dir: Path) -> bool:
    conf_path = model_dir / "sampler.conf"
    if not conf_path.exists():
        print(f"FAIL {model_dir.name}: no sampler.conf (sampler-audit gate — "
              f"see CLAUDE.md 'Sampler recipes')")
        return False

    conf = parse_conf(conf_path)
    mode = conf.get("SAMPLER_MODE", "")
    if mode in ("external", "none-published"):
        note = conf.get("SAMPLER_NOTE", "(no SAMPLER_NOTE given)")
        print(f"PASS {model_dir.name}: sampler.conf SAMPLER_MODE={mode} — {note}")
        return True

    declared = {k: conf[k] for k in SAMPLER_KEYS if k in conf}
    if not declared:
        print(f"FAIL {model_dir.name}: sampler.conf has no SAMPLER_* values and "
              f"no SAMPLER_MODE — nothing to check against, declare something")
        return False

    files = script_files(model_dir)
    if not files:
        print(f"FAIL {model_dir.name}: sampler.conf declares values but no "
              f"serve script/compose overlay found in {model_dir}")
        return False

    text = "\n".join(f.read_text() for f in files)
    tokens = tokenize(text)

    missing = []
    for key, flag in SAMPLER_KEYS.items():
        if key not in declared:
            continue
        if not flag_present(tokens, flag, declared[key]):
            missing.append(f"{flag} {declared[key]}")

    if missing:
        print(f"FAIL {model_dir.name}: sampler.conf declares "
              f"{', '.join(missing)} not found (matching) in "
              f"{', '.join(f.name for f in files)}")
        return False

    summary = " ".join(f"{SAMPLER_KEYS[k]}={v}" for k, v in declared.items())
    print(f"PASS {model_dir.name}: sampler.conf matches serve script(s) ({summary})")
    return True


# ---- drift (Part 2c) ----

WINDOW_RE = re.compile(
    r"temperature|--temp\b|\btemp\s*[=:]|"
    r"top[-_ ]?p|top[-_ ]?k|min[-_ ]?p|"
    r"presence[-_ ]?penalty|repetition[-_ ]?penalty|repeat[-_ ]?penalty|"
    r"sampling param",
    re.IGNORECASE)


def extract_sampling_region(card_text: str) -> str:
    """Grep-window extraction: every line matching a sampling keyword plus 2
    lines of context on each side, deduped, in original order. Good enough to
    detect a card changing its recommended numbers without diffing the whole
    (often huge) README."""
    lines = card_text.splitlines()
    keep = set()
    for i, line in enumerate(lines):
        if WINDOW_RE.search(line):
            for j in range(max(0, i - 2), min(len(lines), i + 3)):
                keep.add(j)
    region = "\n".join(lines[i] for i in sorted(keep))
    return region


def fetch(url: str) -> str:
    r = subprocess.run(
        ["curl", "-fsSL", "-m", "30", url],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"curl failed (rc={r.returncode}): {r.stderr.strip()[:200]}")
    return r.stdout


def rewrite_conf_hash(conf_path: Path, new_hash: str):
    lines = conf_path.read_text().splitlines()
    out = []
    written = False
    for line in lines:
        if line.startswith("SAMPLER_CARD_HASH="):
            out.append(f"SAMPLER_CARD_HASH={new_hash}")
            written = True
        else:
            out.append(line)
    if not written:
        out.append(f"SAMPLER_CARD_HASH={new_hash}")
    conf_path.write_text("\n".join(out) + "\n")


def drift(model_dir: Path) -> bool:
    """Returns True if OK (no drift, consistency check passes), False otherwise."""
    ok = check(model_dir)

    conf_path = model_dir / "sampler.conf"
    if not conf_path.exists():
        return False
    conf = parse_conf(conf_path)
    url = conf.get("SAMPLER_SOURCE_URL", "")
    if not url:
        return ok  # external/none-published or otherwise no card to diff against

    try:
        card_text = fetch(url)
    except Exception as e:
        print(f"DRIFT {model_dir.name}: source URL unreachable ({e}) — {url}")
        return False

    region = extract_sampling_region(card_text)
    new_hash = hashlib.sha256(region.encode("utf-8", "replace")).hexdigest()
    old_hash = conf.get("SAMPLER_CARD_HASH", "")

    if not old_hash:
        rewrite_conf_hash(conf_path, new_hash)
        print(f"INFO {model_dir.name}: recorded initial SAMPLER_CARD_HASH ({new_hash[:12]}...)")
        return ok

    if new_hash != old_hash:
        print(f"DRIFT {model_dir.name}: card's sampling-recommendation region changed "
              f"(hash {old_hash[:12]}... -> {new_hash[:12]}...) — re-check {url}")
        return False

    print(f"OK   {model_dir.name}: card hash unchanged ({new_hash[:12]}...)")
    return ok


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("check", "drift"):
        print(f"usage: {sys.argv[0]} check|drift <model_dir>", file=sys.stderr)
        sys.exit(2)
    cmd, model_dir = sys.argv[1], Path(sys.argv[2])
    ok = check(model_dir) if cmd == "check" else drift(model_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
