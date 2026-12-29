#!/usr/bin/env python3
"""Gate the structural diffs that ``ast_equiv`` reports against a signed ledger.

``ast_equiv`` compares the AST of every definition before and after the
refactor.  Any difference at all is a ``structural`` diff, which is the right
default: a refactor that is supposed to move code and nothing else should
produce none.  Batches that rename identifiers or rewrite docstrings cannot
satisfy that, because ``ast.dump`` carries docstrings inside the class body and
an added ``@property`` is a new node in it.

Turning the check off for those batches would retire the one signal that has
actually been catching things.  Instead every accepted difference is written
down here with the reason it is safe, and keyed by a hash of the diff itself.
The gate then enforces something stronger than "zero structural": it enforces
that the set of differences is *exactly* the reviewed set.  A new one fails.  A
change to an already-accepted one fails too, because the hash moves.

Usage:
    structural_ledger.py --ast <ast.json> --ledger <accepted_structural.json>
    structural_ledger.py --ast <ast.json> --ledger <...> --record   # after review
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def diff_key(entry: dict) -> str:
    return f"{entry.get('before', '?')} -> {entry.get('after', '?')}"


def diff_hash(entry: dict) -> str:
    body = "\n".join(entry.get("diff") or [])
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def load_structural(ast_json: Path) -> list[dict]:
    payload = json.loads(ast_json.read_text(encoding="utf-8"))
    return payload.get("structural_diffs") or []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ast", required=True, type=Path)
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument(
        "--record",
        action="store_true",
        help="rewrite the ledger from the current diffs; only after a human has read them",
    )
    args = ap.parse_args()

    if not args.ast.is_file():
        print(f"[ledger] no ast report at {args.ast}", file=sys.stderr)
        return 2

    current = {diff_key(e): diff_hash(e) for e in load_structural(args.ast)}

    if args.record:
        existing = (
            json.loads(args.ledger.read_text(encoding="utf-8"))
            if args.ledger.is_file()
            else {"accepted": {}}
        )
        reasons = {k: v.get("reason", "") for k, v in existing.get("accepted", {}).items()}
        # Rewrite the "accepted" map from the current diffs, but carry every other
        # top-level key across untouched.  "accepted_deletions" in particular is
        # maintained by hand and is not derivable from an AST report, so rebuilding
        # the file from scratch used to drop it and turn the next run red for a
        # reason that had nothing to do with the change being recorded.
        payload = dict(existing)
        payload["_comment"] = (
            "Structural AST diffs reviewed and accepted. A diff not listed here, or one "
            "whose hash moved, fails the gate."
        )
        payload["accepted"] = {
            k: {"hash": h, "reason": reasons.get(k, "TODO: state why this is behaviour-preserving")}
            for k, h in sorted(current.items())
        }
        args.ledger.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"[ledger] recorded {len(current)} diff(s) -> {args.ledger}")
        return 0

    accepted = (
        json.loads(args.ledger.read_text(encoding="utf-8")).get("accepted", {})
        if args.ledger.is_file()
        else {}
    )

    undeclared = sorted(k for k in current if k not in accepted)
    moved = sorted(k for k in current if k in accepted and accepted[k]["hash"] != current[k])
    stale = sorted(k for k in accepted if k not in current)

    print(f"[ledger] structural diffs: {len(current)} · accepted: {len(accepted)}")
    for k in sorted(current):
        state = "NEW" if k in undeclared else ("CHANGED" if k in moved else "ok")
        print(f"  [{state:>7}] {k}")
    for k in stale:
        print(f"  [  stale] {k}  (accepted but no longer present -- prune the ledger)")

    if undeclared or moved:
        print(
            "\n[ledger] REFUSED: read each diff above, satisfy yourself it cannot change "
            "behaviour, write the reason into the ledger, then re-run with --record.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
