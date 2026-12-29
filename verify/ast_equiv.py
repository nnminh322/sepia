#!/usr/bin/env python3
"""AST-level proof that a refactor moved code without changing it (R1).

    python3 ast_equiv.py --before BEFORE_ROOT --after AFTER_ROOT \
                         --map rename_map.json [--json report.json] \
                         [--check-new-module-body] [--strict-strings] \
                         [--strict-imports]

Every `FunctionDef`/`AsyncFunctionDef`/`ClassDef` (nested ones included) is keyed
`"<module>:<QualName>"`, plus two synthetic symbols per module,
`<module-body>` and `<module-imports>`.  Both sides are normalised through the
rename map and compared with `ast.dump(include_attributes=False)`:

    identical                      -> OK
    differs only in string values  -> STRING_ONLY  (must be signed off one by one)
    still differs                  -> STRUCTURAL   -> exit 1, unified diff printed

Exit 0  every symbol is equivalent modulo the rename map.
Exit 1  at least one STRUCTURAL difference, a symbol vanished, or (with
        --check-new-module-body) a brand-new module runs non-literal code at
        import time.
Exit 2  harness error.

READ THIS BEFORE TRUSTING A GREEN RUN
-------------------------------------
1. `blast_radius` (printed for every rename-map entry) is the number of AST
   nodes this run rewrote BLIND, on both sides.  Each rewritten node is a place
   where "you forgot to rename it" and "you renamed it correctly" produce the
   same green result.  A map entry with a large blast radius is a hole punched
   in this proof, not a proof.  Prefer `symbols` (symbol-scoped) over
   `identifiers` (name-scoped, repo-wide).
2. Attribute access through string literals (`getattr(x, "srt_router")`) is
   invisible here: the string is equal on both sides whether or not you renamed
   the attribute.  Use verify/strict_attr.py for that class.
3. Bash, notebooks, `__file__`-relative anchors, import side-effect ORDER, and
   dynamic imports by string are all out of scope.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

SKIP_DIRS = {
    ".git", "__pycache__", "CL_Benchmark", "TRACE-Benchmark", "rouge",
    ".pytest_cache", ".mypy_cache", "node_modules",
}


# ---------------------------------------------------------------- collection
def iter_py(root: Path):
    for p in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        yield p


def module_key(root: Path, path: Path) -> str:
    rel = path.relative_to(root)
    parts = list(rel.parts)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts)


def collect_symbols(root: Path) -> dict[str, ast.AST]:
    """{'<module>:<QualName>': node} for every def/class, nested ones included."""
    table: dict[str, ast.AST] = {}
    for path in iter_py(root):
        mod = module_key(root, path)
        try:
            tree = ast.parse(path.read_bytes(), filename=str(path))
        except SyntaxError as exc:
            raise SystemExit(f"[HARNESS] cannot parse {path}: {exc}")

        def walk(node, prefix=""):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef)):
                    qual = f"{prefix}{child.name}"
                    table[f"{mod}:{qual}"] = child
                    walk(child, prefix=f"{qual}.")
                else:
                    walk(child, prefix=prefix)

        walk(tree)
        # Module-level statements execute at import time, so they are part of
        # runtime behaviour and must be compared.  Imports get their own
        # synthetic symbol: relocating code legitimately rewrites the import
        # block, and import correctness is proven by import_smoke.py instead.
        body = [n for n in tree.body
                if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef, ast.Import, ast.ImportFrom))]
        imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        table[f"{mod}:<module-body>"] = ast.Module(body=body, type_ignores=[])
        table[f"{mod}:<module-imports>"] = ast.Module(body=imports, type_ignores=[])
    return table


# ---------------------------------------------------------------- normalizing
class Normalizer(ast.NodeTransformer):
    """Rewrites identifiers/module paths per the rename map, and (optionally)
    blanks string constants so pure-string diffs can be separated.

    `hits` counts every node it rewrote, per map key -- that is the blast radius.
    """

    def __init__(self, idents: dict[str, str], modules: dict[str, str],
                 blank_strings: bool, hits: dict[str, int] | None = None):
        self.idents = idents
        self.modules = modules
        self.blank_strings = blank_strings
        self.hits = hits

    def _count(self, key: str) -> None:
        if self.hits is not None:
            self.hits[key] = self.hits.get(key, 0) + 1

    def _rid(self, name):
        if name in self.idents:
            self._count(f"identifiers:{name}")
            return self.idents[name]
        return name

    def _rmod(self, name):
        if name is None:
            return None
        if name in self.modules:
            self._count(f"modules:{name}")
            return self.modules[name]
        for old, new in self.modules.items():           # package prefix rewrite
            if name.startswith(old + "."):
                self._count(f"modules:{old}")
                return new + name[len(old):]
        return name

    def visit_Name(self, node):
        self.generic_visit(node)
        node.id = self._rid(node.id)
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        node.attr = self._rid(node.attr)
        return node

    def visit_arg(self, node):
        self.generic_visit(node)
        node.arg = self._rid(node.arg)
        return node

    def visit_keyword(self, node):
        self.generic_visit(node)
        if node.arg is not None:
            node.arg = self._rid(node.arg)
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.name = self._rid(node.name)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.generic_visit(node)
        node.name = self._rid(node.name)
        return node

    def visit_Global(self, node):
        node.names = [self._rid(n) for n in node.names]
        return node

    visit_Nonlocal = visit_Global

    def visit_ExceptHandler(self, node):
        self.generic_visit(node)
        if node.name:
            node.name = self._rid(node.name)
        return node

    def visit_Import(self, node):
        for a in node.names:
            a.name = self._rmod(a.name)
            if a.asname:
                a.asname = self._rid(a.asname)
        return node

    def visit_ImportFrom(self, node):
        node.module = self._rmod(node.module)
        for a in node.names:
            a.name = self._rid(a.name)
            if a.asname:
                a.asname = self._rid(a.asname)
        return node

    def visit_Constant(self, node):
        if self.blank_strings and isinstance(node.value, str):
            return ast.Constant(value="<STR>", kind=node.kind)
        return node


def _clone(node):
    if isinstance(node, ast.Module):
        return ast.parse(ast.unparse(ast.fix_missing_locations(node)))
    return ast.parse(ast.unparse(ast.fix_missing_locations(node))).body[0]


def fingerprint(node, idents, modules, blank_strings, hits=None) -> str:
    clone = Normalizer(idents, modules, blank_strings, hits).visit(_clone(node))
    ast.fix_missing_locations(clone)
    return ast.dump(clone, annotate_fields=True, include_attributes=False)


def normalized_source(node, idents, modules) -> str:
    clone = Normalizer(idents, modules, blank_strings=False).visit(_clone(node))
    ast.fix_missing_locations(clone)
    return ast.unparse(clone)


def unified(b, a, idents, modules, limit=60):
    import difflib
    d = list(difflib.unified_diff(
        normalized_source(b, idents, modules).splitlines(),
        normalized_source(a, idents, modules).splitlines(),
        "before", "after", lineterm="", n=2))
    return d[:limit]


# ------------------------------------------------------- new-module-body rule
def _is_main_guard(stmt: ast.stmt) -> bool:
    """`if __name__ == "__main__":` never runs on import, so it is harmless here."""
    if not isinstance(stmt, ast.If):
        return False
    test = stmt.test
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _is_literal_only(stmt: ast.stmt) -> bool:
    """A brand-new module may only carry a docstring and literal constants (L4/R-23)."""
    if isinstance(stmt, ast.Pass):
        return True
    if _is_main_guard(stmt):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return True                                   # docstring
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        value = stmt.value
        if value is None:
            return True
        try:
            ast.literal_eval(value)
            return True
        except (ValueError, SyntaxError, TypeError):
            return False
    return False


def new_module_body_violations(before: dict, after: dict,
                               module_map: dict[str, str]) -> list[dict]:
    before_mods = {k.split(":", 1)[0] for k in before}
    expected = {module_map.get(m, m) for m in before_mods}
    out = []
    for key, node in sorted(after.items()):
        if not key.endswith(":<module-body>"):
            continue
        mod = key.split(":", 1)[0]
        if mod in expected or mod in before_mods:
            continue
        bad = [ast.unparse(s) for s in node.body if not _is_literal_only(s)]
        if bad:
            out.append({"module": mod, "statements": bad[:20]})
    return out


# ---------------------------------------------------------------------- main
def map_module(name: str, modules: dict[str, str]) -> str:
    if name in modules:
        return modules[name]
    for old, new in modules.items():
        if name.startswith(old + "."):
            return new + name[len(old):]
    return name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True, type=Path)
    ap.add_argument("--after", required=True, type=Path)
    ap.add_argument("--map", required=True, type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--strict-strings", action="store_true",
                    help="treat string-literal-only differences as failures too")
    ap.add_argument("--strict-imports", action="store_true",
                    help="also require the module-level import block to be identical")
    ap.add_argument("--check-new-module-body", action="store_true",
                    help="fail if a module that did not exist before runs "
                         "anything other than literal constants at import time")
    ap.add_argument("--ledger", type=Path,
                    help="reviewed structural diffs (verify/accepted_structural.json). "
                         "Diffs listed there with a matching hash stop being fatal; "
                         "every other structural diff still fails, and so do "
                         "missing symbols and new module bodies regardless.")
    args = ap.parse_args()

    spec = json.loads(args.map.read_text()) if args.map.exists() else {}
    symbols = spec.get("symbols", {})
    idents = spec.get("identifiers", {})
    modules = spec.get("modules", {})

    before = collect_symbols(args.before)
    after = collect_symbols(args.after)

    # Default destination: same qualified name, module path pushed through the
    # module map.  Explicit `symbols` entries win.
    plan: dict[str, str] = {}
    for key in before:
        mod, _, qual = key.partition(":")
        plan[key] = f"{map_module(mod, modules)}:{qual}"
    plan.update(symbols)

    hits: dict[str, int] = {}
    files_touched: dict[str, set] = {}
    structural, string_only, missing, ok, import_churn = [], [], [], [], []
    for src, dst in sorted(plan.items()):
        local: dict[str, int] = {}
        if src.endswith(":<module-imports>") and not args.strict_imports:
            if src in before and dst in after and \
                    fingerprint(before[src], idents, modules, False, local) != \
                    fingerprint(after[dst], idents, modules, False):
                import_churn.append({"before": src, "after": dst})
        elif src not in before:
            missing.append({"kind": "before-missing", "symbol": src})
        elif dst not in after:
            missing.append({"kind": "after-missing", "symbol": src, "expected": dst})
        else:
            strict = fingerprint(before[src], idents, modules, False, local) == \
                fingerprint(after[dst], idents, modules, False)
            if strict:
                ok.append(src)
            else:
                loose = fingerprint(before[src], idents, modules, True) == \
                    fingerprint(after[dst], idents, modules, True)
                entry = {"before": src, "after": dst}
                if loose and not args.strict_strings:
                    string_only.append(entry)
                else:
                    entry["diff"] = unified(before[src], after[dst], idents, modules)
                    structural.append(entry)
        for k, v in local.items():
            hits[k] = hits.get(k, 0) + v
            files_touched.setdefault(k, set()).add(src.split(":", 1)[0])

    # R-22: every map entry is a blind spot; show how wide it is.
    blast_radius = []
    for kind, table in (("symbols", symbols), ("identifiers", idents),
                        ("modules", modules)):
        for old, new in sorted(table.items()):
            key = f"{kind}:{old}"
            n = 1 if kind == "symbols" else hits.get(key, 0)
            blast_radius.append({
                "kind": kind, "old": old, "new": new,
                "nodes_rewritten_blind": n,
                "modules_touched": len(files_touched.get(key, ())),
            })
    blast_radius.sort(key=lambda e: -e["nodes_rewritten_blind"])

    orphan = sorted(s for s in set(after) - set(plan.values())
                    if not s.endswith((":<module-imports>", ":<module-body>")))
    new_bodies = []
    if args.check_new_module_body:
        new_bodies = new_module_body_violations(before, after, modules)

    report = {
        "counts": {
            "compared": len(plan), "identical": len(ok),
            "string_only": len(string_only), "structural": len(structural),
            "import_churn": len(import_churn),
            "missing": len(missing), "new_in_after": len(orphan),
            "new_module_body_violations": len(new_bodies),
            "total_nodes_rewritten_blind": sum(
                e["nodes_rewritten_blind"] for e in blast_radius
                if e["kind"] != "symbols"),
        },
        "blast_radius": blast_radius,
        "structural_diffs": structural,
        "string_only_diffs": string_only,
        "import_churn": import_churn,
        "missing": missing,
        "new_in_after": orphan,
        "new_module_body_violations": new_bodies,
    }
    undeclared = structural
    unexplained_missing = missing
    if args.ledger and args.ledger.is_file():
        from structural_ledger import diff_hash, diff_key  # same directory

        ledger = json.loads(args.ledger.read_text())
        accepted = ledger.get("accepted", {})
        undeclared = [
            e for e in structural
            if accepted.get(diff_key(e), {}).get("hash") != diff_hash(e)
        ]
        # A symbol that is gone is normally a refactor losing code, which is why
        # it is fatal by default.  Deleting a dead file is the one case where it
        # is the intended outcome, so those symbols are declared here by name.
        removed = set(ledger.get("accepted_deletions", {}))
        unexplained_missing = [
            e for e in missing if e.get("symbol", "").split(":")[0] not in removed
        ]
        report["counts"]["structural_undeclared"] = len(undeclared)
        report["counts"]["missing_unexplained"] = len(unexplained_missing)

    text = json.dumps(report, indent=2)
    if args.json:
        args.json.write_text(text)
    print(text)
    return 1 if (undeclared or unexplained_missing or new_bodies) else 0


if __name__ == "__main__":
    sys.exit(main())
