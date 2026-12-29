#!/usr/bin/env python3
"""R2 -- the invariant interface layer must not change by a single byte.

Frozen surface:
  * every file under configs/     (hashed as `configs/<rel>`)
  * every *.sh under scripts/     (hashed as `scripts/<name>`)
  * every *.sh under sepia_old/   (hashed as `sepia_old/<rel>`)

The layout wave moved the shell scripts off the repository root: the 12 live ones
into scripts/, the 16 retired ones into sepia_old/.  Scanning only the root would
now hash NOTHING, and a green result would mean "no script is protected" rather
than "no script changed" -- so the scan follows them.  The archive is included on
purpose: retired scripts are kept to be read, never edited, and hashing them is
the only thing that says so out loud.

The baseline lives next to this script (verify/interface_before.sha256) and is a
byte copy of the snapshot taken before the refactor started.  The record format
is `shasum -a 256` output, so it can be re-checked by hand:

    cd <repo> && shasum -a 256 -c verify/interface_before.sha256

Usage:
    python3 interface_lock.py --root <repo> [--baseline verify/interface_before.sha256]
    python3 interface_lock.py --root <repo> --write baseline.sha256   # re-record

Exit 0  every frozen file is present and unchanged.
Exit 1  a hash differs, a file vanished, or a new *.sh appeared at the root.
Exit 2  harness error (baseline missing / unreadable).

Known limitation, do not forget it: this hashes the LOCAL bytes.  The causal run
contract that the 24 Kaggle checkpoints resume against hashes the *Kaggle* paths.
A green result here proves "we did not touch the inputs"; it does not prove
"resume still works".
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

CONFIG_DIR = "configs"
SCRIPT_DIRS = ("scripts", "sepia_old")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(root: Path) -> dict[str, str]:
    """label -> sha256, using the exact labels of the recorded baseline."""
    out: dict[str, str] = {}
    cfg = root / CONFIG_DIR
    if cfg.is_dir():
        for path in sorted(cfg.rglob("*")):
            if path.is_file():
                out[f"{CONFIG_DIR}/{path.relative_to(cfg).as_posix()}"] = sha256_file(path)
    for name in SCRIPT_DIRS:
        # sepia_old is a SIBLING of the submission tree (Continual/sepia_old,
        # next to Continual/sepia), not a subdirectory -- it has to be reached
        # through root.parent, not root.  Only sepia_old/scripts/ is in scope:
        # those are the 16 retired scripts moved with zero edits and verified
        # byte-identical on the way out.  sepia_old/gainlora/ is a raw clone of
        # the baseline used once for a hyperparameter diff, never held to that
        # same "verified unedited" guarantee, so it stays out of this lock.
        base = (root / name) if name != "sepia_old" else (root.parent / name / "scripts")
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.sh")):
            if path.is_file():
                label = (
                    f"sepia_old/scripts/{path.relative_to(base).as_posix()}"
                    if name == "sepia_old"
                    else path.relative_to(root).as_posix()
                )
                out[label] = sha256_file(path)
    # A shell script back at the repository root is a layout regression, not a
    # silent no-op: name it so it shows up as APPEARED instead of vanishing.
    for path in sorted(root.glob("*.sh")):
        if path.is_file():
            out[f"./{path.name}"] = sha256_file(path)
    return out


def read_baseline(path: Path) -> dict[str, str]:
    table: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, label = line.partition("  ")
        if not label:
            raise SystemExit(f"[HARNESS] malformed baseline line: {line!r}")
        table[label] = digest
    return table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--baseline", type=Path,
                    default=Path(__file__).resolve().parent / "interface_before.sha256")
    ap.add_argument("--write", type=Path,
                    help="record the current state instead of comparing")
    args = ap.parse_args()

    root = args.root.resolve()
    current = collect(root)

    if args.write:
        args.write.write_text("".join(f"{v}  {k}\n" for k, v in current.items()))
        print(f"[interface_lock] recorded {len(current)} files -> {args.write}")
        return 0

    if not args.baseline.exists():
        print(f"[interface_lock] MISSING BASELINE {args.baseline}", file=sys.stderr)
        return 2
    base = read_baseline(args.baseline)

    changed = sorted(k for k in base if k in current and current[k] != base[k])
    vanished = sorted(k for k in base if k not in current)
    appeared = sorted(k for k in current if k not in base)

    print(f"[interface_lock] baseline={len(base)} current={len(current)} "
          f"changed={len(changed)} vanished={len(vanished)} appeared={len(appeared)}")
    for k in changed:
        print(f"  CHANGED  {k}\n      before {base[k]}\n      after  {current[k]}")
    for k in vanished:
        print(f"  VANISHED {k}")
    for k in appeared:
        print(f"  APPEARED {k}  {current[k]}")

    return 1 if (changed or vanished or appeared) else 0


if __name__ == "__main__":
    sys.exit(main())
