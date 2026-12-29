#!/usr/bin/env python3
"""§9.10 E10 -- 100 % module-level symbol census for a file about to be SPLIT.

    python3 verify/symbol_census.py --root R --module src/core/tbdpen_router.py \
        [--module src/core/copula_factor.py] --map verify/rename_map.json \
        [--json census.json]

Why this exists (§2.0): a SPLIT that forgets ONE module-level name does not fail
loudly.  A forgotten global becomes a NameError only on the branch that reads it;
a forgotten `try/except ImportError` binding silently keeps the old module's
object, so `patch("<old module>.KMeans")` still patches something -- just not the
object the moved consumer reads.  So every module-level binding must be assigned
a destination EXPLICITLY, in writing, before anything moves.

For each module-level binding the census reports:

  kind            function | class | global | import | import-guard
  line            definition line in the source module
  used_by         the top-level symbols of THIS module that read the name, with
                  line numbers  (this is what §2.0 rule 1 and rule 3 are about)
  dest_by_user    the declared destination of each of those users
  external        `from <module> import <name>` sites elsewhere in the repo
  dest            declared destination file, from map["census"][<module>][<name>]
  status          OK | PENDING (dest file not created yet) | MISSING_AT_DEST
                  | UNASSIGNED

Rule flags (advisory in the report, they do not by themselves fail the run):

  RULE1  a `global` whose users end up in >= 2 different destination files
         -- §2.0 rule 1: do not split it, or keep ONE definition and import it.
  RULE3  an `import-guard` (a name bound inside a module-level try/except) whose
         users end up in a different file than the guard -- §2.0 rule 3.

Exit 0  every module-level binding is assigned, and every already-created
        destination really defines it.
Exit 1  at least one UNASSIGNED or MISSING_AT_DEST binding.
Exit 2  harness error.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

SKIP_DIRS = {
    ".git", "__pycache__", "CL_Benchmark", "TRACE-Benchmark", "rouge",
    ".pytest_cache", ".mypy_cache", "node_modules", "gainlora",
    "runlogs", "results", "logs_and_outputs", "routing_dr",
}

STAY = "STAY"


def module_dotted(rel: Path) -> str:
    parts = list(rel.parts)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts)


# --------------------------------------------------------------- collection
def _binding_names(node: ast.AST) -> list[tuple[str, str]]:
    """[(name, kind)] bound by ONE statement, ignoring nested scopes."""
    out: list[tuple[str, str]] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        out.append((node.name, "function"))
    elif isinstance(node, ast.ClassDef):
        out.append((node.name, "class"))
    elif isinstance(node, ast.Assign):
        for tgt in node.targets:
            for sub in ast.walk(tgt):
                if isinstance(sub, ast.Name):
                    out.append((sub.id, "global"))
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        if isinstance(node.target, ast.Name):
            out.append((node.target.id, "global"))
    elif isinstance(node, ast.Import):
        for a in node.names:
            out.append((a.asname or a.name.split(".")[0], "import"))
    elif isinstance(node, ast.ImportFrom):
        for a in node.names:
            out.append((a.asname or a.name, "import"))
    return out


def census_of(path: Path) -> dict:
    """{name: {kind, line, guarded}} for every module-level binding."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    table: dict[str, dict] = {}

    def visit(body: list[ast.stmt], guarded: bool) -> None:
        for stmt in body:
            for name, kind in _binding_names(stmt):
                if guarded and kind == "import":
                    kind = "import-guard"
                # first binding wins for the line number; a re-bind (the
                # `KMeans = None` fallback) only marks it guarded.
                entry = table.setdefault(
                    name, {"kind": kind, "line": stmt.lineno, "guarded": guarded}
                )
                if guarded:
                    entry["guarded"] = True
                    if entry["kind"] == "import":
                        entry["kind"] = "import-guard"
            # module-level control flow still binds module-level names
            if isinstance(stmt, ast.Try):
                visit(stmt.body, True)
                for h in stmt.handlers:
                    visit(h.body, True)
                visit(stmt.orelse, True)
                visit(stmt.finalbody, True)
            elif isinstance(stmt, (ast.If, ast.While, ast.For, ast.With)):
                visit(stmt.body, guarded)
                visit(getattr(stmt, "orelse", []), guarded)
    visit(tree.body, False)
    return table, tree


def top_level_owner_uses(tree: ast.Module, names: set[str]) -> dict[str, list]:
    """{name: [(owner, line), ...]} -- which top-level symbol reads which name."""
    uses: dict[str, list] = {n: [] for n in names}

    def owner_name(stmt: ast.stmt) -> str:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return stmt.name
        return "<module-body>"

    for stmt in tree.body:
        owner = owner_name(stmt)
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and node.id in uses:
                if node is getattr(stmt, "name", None):
                    continue
                if owner == node.id and isinstance(
                    stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    # self-reference inside its own body still counts
                    pass
                uses[node.id].append([owner, node.lineno])
    return uses


def external_importers(root: Path, dotted: str, names: set[str]) -> dict[str, list]:
    """{name: ['<relpath>:<line>', ...]} for `from <dotted> import <name>`."""
    out: dict[str, list] = {n: [] for n in names}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        try:
            tree = ast.parse(p.read_bytes(), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == dotted:
                for a in node.names:
                    if a.name in out:
                        out[a.name].append(f"{rel}:{node.lineno}")
    return out


def defines(path: Path, name: str) -> bool:
    if not path.exists():
        return False
    table, _ = census_of(path)
    return name in table


# ---------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--module", action="append", required=True)
    ap.add_argument("--map", required=True, type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    root = args.root.resolve()
    spec = json.loads(args.map.read_text()) if args.map.exists() else {}
    declared = spec.get("census", {})

    report: dict[str, dict] = {}
    bad = 0
    for modrel in args.module:
        src = root / modrel
        if not src.exists():
            print(f"[HARNESS] no such module: {src}", file=sys.stderr)
            return 2
        table, tree = census_of(src)
        dotted = module_dotted(Path(modrel))
        uses = top_level_owner_uses(tree, set(table))
        ext = external_importers(root, dotted, set(table))
        want = declared.get(modrel, {})

        rows = {}
        for name, info in sorted(table.items()):
            entry = want.get(name)
            dest = None
            why = ""
            if isinstance(entry, str):
                dest = entry
            elif isinstance(entry, dict):
                dest = entry.get("dest")
                why = entry.get("why", "")
            status = "UNASSIGNED"
            if dest is None:
                bad += 1
            elif dest in (STAY, modrel):
                dest = modrel
                status = "OK" if defines(src, name) else "MISSING_AT_DEST"
                if status != "OK":
                    bad += 1
            else:
                dpath = root / dest
                if not dpath.exists():
                    status = "PENDING"
                elif defines(dpath, name):
                    status = "OK"
                else:
                    status = "MISSING_AT_DEST"
                    bad += 1

            users = uses.get(name, [])
            dest_by_user = {}
            for owner, _ln in users:
                d = want.get(owner)
                d = d.get("dest") if isinstance(d, dict) else d
                dest_by_user[owner] = modrel if d in (None, STAY) else d
            flags = []
            fanout = {v for k, v in dest_by_user.items() if k != name}
            if info["kind"] == "global" and len(fanout) >= 2:
                flags.append("RULE1")
            if info["kind"] == "import-guard" and any(
                d != (dest or modrel) for d in fanout
            ):
                flags.append("RULE3")
            rows[name] = {
                "kind": info["kind"],
                "line": info["line"],
                "dest": dest,
                "why": why,
                "status": status,
                "used_by": users,
                "dest_by_user": dest_by_user,
                "external": ext.get(name, []),
                "flags": flags,
            }
        report[modrel] = {
            "module": dotted,
            "n_module_level_symbols": len(rows),
            "symbols": rows,
        }

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json:
        args.json.write_text(text)

    for modrel, blk in report.items():
        print(f"\n### {modrel}  ({blk['n_module_level_symbols']} module-level symbols)")
        print(f"{'symbol':34s} {'kind':13s} {'line':>5s}  {'status':15s} dest")
        for name, r in blk["symbols"].items():
            flag = (" [" + ",".join(r["flags"]) + "]") if r["flags"] else ""
            print(f"{name:34s} {r['kind']:13s} {r['line']:5d}  "
                  f"{r['status']:15s} {r['dest'] or '-'}{flag}")
    print(f"\n[symbol_census] modules={len(report)} "
          f"symbols={sum(b['n_module_level_symbols'] for b in report.values())} "
          f"problems={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
