#!/usr/bin/env python3
"""The check the AST-equivalence step CANNOT do: `__file__`-relative anchors.

`ROOT = Path(__file__).resolve().parents[2]` is byte-identical before and after
a move, so ast_equiv.py will happily call it unchanged -- while it now points at
a completely different directory.  This repo has 40 such expressions, several of
them at depth 3, and several that feed sys.path.insert.  Moving one file one
level changes what they resolve to, silently.

    python3 file_anchor_audit.py --root R --out anchors.json
    python3 file_anchor_audit.py --root R --out after.json --baseline before.json \
        --map rename_map.json

Comparison rule: for every anchor expression, the RESOLVED repo-relative
directory must be identical before and after.  The file the expression lives in
is matched through rename_map["files"], so a moved file is still tracked.

A file that changes directory depth CANNOT keep the same expression text -- the
whole point is that `parents[2]` has to become `parents[3]`.  Comparing the text
alone would then report every correct fix as a lost anchor, and the only way to
go green would be to re-record the baseline, which proves nothing.  So the
expression itself is renameable, through rename_map["anchors"]:

    "anchors": {
      "<old path>": {
        "<old expr>": {"to": "<new expr>", "why": "..."},
        "<old expr>": {"to": "<new expr>", "resolves_to": "<dir>", "why": "..."},
        "<old expr>": {"to": null, "why": "nested inside the anchor above"}
      }
    }

`to` renames the expression and still demands it resolve to the SAME directory
as before -- that is the check worth having, and a wrong new depth fails it.
`resolves_to` declares an intended change of target and is the only way to move
one.  `to: null` says the expression was never used on its own; the tool refuses
it unless the text really is nested inside another anchor of the same file that
carries a `to`.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", "CL_Benchmark", "TRACE-Benchmark", "rouge",
             ".pytest_cache", "node_modules"}


def depth_of(node: ast.AST) -> int | None:
    """Number of directory levels an expression climbs above __file__.
    Returns None if the expression is not rooted at __file__."""
    if isinstance(node, ast.Name) and node.id == "__file__":
        return 0
    if isinstance(node, ast.Call):
        fn = node.func
        # os.path.dirname(x) / os.path.abspath(x) / os.path.realpath(x)
        if isinstance(fn, ast.Attribute):
            if fn.attr in ("dirname",):
                inner = depth_of(node.args[0]) if node.args else None
                return None if inner is None else inner + 1
            if fn.attr in ("abspath", "realpath", "resolve", "expanduser",
                           "absolute"):
                base = depth_of(node.args[0]) if node.args else depth_of(fn.value)
                return base
        # Path(__file__)
        if isinstance(fn, ast.Name) and fn.id in ("Path", "_P", "PurePath"):
            return depth_of(node.args[0]) if node.args else None
        if isinstance(fn, ast.Attribute) and fn.attr == "joinpath":
            return depth_of(fn.value)
    if isinstance(node, ast.Attribute):
        if node.attr == "parent":
            inner = depth_of(node.value)
            return None if inner is None else inner + 1
        if node.attr in ("parents",):
            return depth_of(node.value)
    if isinstance(node, ast.Subscript):        # ....parents[N]
        val = node.value
        if isinstance(val, ast.Attribute) and val.attr == "parents":
            inner = depth_of(val.value)
            idx = node.slice
            if inner is not None and isinstance(idx, ast.Constant) \
                    and isinstance(idx.value, int):
                return inner + idx.value + 1
    return None


def scan(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        try:
            tree = ast.parse(p.read_bytes(), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Call, ast.Attribute, ast.Subscript)):
                continue
            d = depth_of(node)
            if d is None or d == 0:
                continue
            # keep only maximal expressions: skip if the parent node also resolves
            src = ast.unparse(node)
            if "__file__" not in src:
                continue
            anchors = out.setdefault(str(rel), {})
            target = p.parents[d - 1] if d - 1 < len(p.parents) else Path("/")
            try:
                resolved = str(target.resolve().relative_to(root.resolve()))
            except ValueError:
                up = len(root.resolve().parts) - len(target.resolve().parts)
                resolved = f"<ABOVE_ROOT+{up}>"
            prev = anchors.get(src)
            if prev is None or prev["depth"] < d:
                anchors[src] = {"depth": d, "resolves_to": resolved or "."}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--map", type=Path)
    ap.add_argument("--ledger", type=Path,
                    help="verify/accepted_structural.json; files listed under "
                         "accepted_deletions are expected to be gone, so losing their "
                         "anchors is not a failure. Drift and every other loss still fail.")
    a = ap.parse_args()
    root = a.root.resolve()
    cur = scan(root)
    a.out.write_text(json.dumps(cur, indent=2, sort_keys=True))

    n = sum(len(v) for v in cur.values())
    if not a.baseline or not a.baseline.exists():
        print(json.dumps({"files_with_anchors": len(cur), "anchors": n}, indent=2))
        return 0

    base = json.loads(a.baseline.read_text())
    fmap, amap = {}, {}
    if a.map and a.map.exists():
        spec = json.loads(a.map.read_text())
        fmap = spec.get("files", {})
        amap = spec.get("anchors", {})

    drift, lost = [], []
    for old_file, exprs in base.items():
        new_file = fmap.get(old_file, old_file)
        now = cur.get(new_file)
        decls = amap.get(old_file, {})
        if now is None:
            lost.append({"before": old_file, "expected_after": new_file})
            continue
        for expr, info in exprs.items():
            decl = decls.get(expr)
            if decl is None:
                target, want = expr, info["resolves_to"]
            elif decl.get("to") is None:
                # Declared subsumed: `dirname(abspath(__file__))` is recorded on
                # its own only because ast.walk sees it inside the expression the
                # file actually uses.  Allowed to disappear ONLY when it really is
                # nested inside another anchor of the same file that IS mapped --
                # checked here, so the escape hatch cannot be used to drop a real
                # anchor.
                host = [e for e in exprs
                        if e != expr and expr in e and decls.get(e, {}).get("to")]
                if not host:
                    lost.append({"file": new_file, "expr": expr,
                                 "note": "declared subsumed, but it is not nested "
                                         "inside a mapped anchor of this file"})
                continue
            else:
                target = decl["to"]
                want = decl.get("resolves_to", info["resolves_to"])
            after = now.get(target)
            if after is None:
                lost.append({"file": new_file, "expr": expr, "expected_expr": target,
                             "note": "anchor expression disappeared"})
            elif after["resolves_to"] != want:
                drift.append({"file": new_file, "expr": target,
                              "before": info["resolves_to"],
                              "after": after["resolves_to"],
                              "declared": want,
                              "depth": info["depth"]})
    # A deleted file takes its anchors with it.  That is a loss only in the
    # sense that the file is gone on purpose, so declared deletions are filtered
    # out here exactly as they are in ast_equiv; anything else still fails.
    removed = set()
    if a.ledger and a.ledger.is_file():
        # Keys are module names ("src.evaluation.foo"); the baseline records paths
        # ("src/evaluation/foo.py"), so translate before comparing.
        removed = {
            name.replace(".", "/") + ".py" for name in
            json.loads(a.ledger.read_text()).get("accepted_deletions", {})
        }
    unexplained = [e for e in lost if e.get("before") not in removed]
    print(json.dumps({"files_with_anchors": len(cur), "anchors": n,
                      "anchor_drift": drift, "anchors_lost": lost,
                      "anchors_lost_unexplained": unexplained}, indent=2))
    return 1 if (drift or unexplained) else 0


if __name__ == "__main__":
    sys.exit(main())
