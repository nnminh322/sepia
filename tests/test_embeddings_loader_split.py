"""Pins for the embedding loader / routing report split and for the flat
`entrypoints/` + `analysis/` layout that replaced the root-level scripts.

`_load_embeddings` was 0/33 statements = 0 % coverage when it moved out of the
root script `analyze_routing.py`, and its importers only break at RUNTIME:
nothing in the suite imported any of them, so a broken import would have been
invisible until an offline analysis run died hours later.  This file closes
three holes:

  * the wiring    -- every import site names the module that really defines the
                     helper, the retired root-script name is gone for good, and
                     no module under `src/` imports back out into a CLI script
                     to reach it;
  * the layout    -- `entrypoints/` and `analysis/` are plain directories, and
                     every bare-name import inside them resolves to a sibling
                     file.  That is the whole reason they may not become
                     packages, and nothing else in the suite would notice;
  * the behaviour -- the strict contract of `_load_embeddings` (never fall back
                     to train, reject Git-LFS pointers, reject ragged/non-finite
                     caches) and the lower/upper triangle arithmetic of
                     `routing_report`.

Nothing here asserts anything new about the code: every number below was read off
the implementation as it stands.
"""

import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest

import routing_report as routing_report_cli
from src.sigroute.embeddings import loader


def _repo_root() -> Path:
    """The repo root is already importable -- that is what the root conftest.py does.

    Computed in a function, not at module level: verify/ast_equiv.py
    --check-new-module-body requires a brand-new module to run nothing but
    literal constants at import time (L4 / R-23).
    """
    return Path(__file__).resolve().parents[1]


# The files that import the moved helpers (§2.7 of REFACTOR_PLAN.md), at their
# post-refactor locations.
IMPORTERS = (
    "analysis/oracle_gap.py",
    "analysis/routing_error_curve.py",
    "analysis/routing_report.py",
    "entrypoints/run_t5_ablation_routing_test.py",
    "src/sigroute/ablation/predict_ap.py",
    "src/sigroute/ablation/ood_abstention.py",
    "src/sigroute/ablation/routing_gate.py",
)
CANONICAL_SOURCES = {"src.sigroute.embeddings.loader"}

# Plain directories on purpose: `python entrypoints/x.py` puts the directory on
# sys.path[0], which is how the scripts inside import each other by bare name.
FLAT_SCRIPT_DIRS = ("entrypoints", "analysis")


# ------------------------------------------------------------------ wiring
def test_the_cli_reaches_the_real_loader_objects():
    """`analysis/routing_report.py` must call the shipped code, not a copy of it."""
    assert routing_report_cli._load_embeddings is loader._load_embeddings
    assert routing_report_cli.routing_report is loader.routing_report


def test_the_retired_root_script_name_is_gone_everywhere_live():
    """`analyze_routing` was a re-export shim; no live module may still name it."""
    root = _repo_root()
    offenders = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if rel.parts[0] in {"sepia_old", "legacy", "gainlora", "rouge",
                            "data/CL_Benchmark", "data/TRACE-Benchmark", "runlogs"}:
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "analyze_routing":
                offenders.append(f"{rel}:{node.lineno}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "analyze_routing":
                        offenders.append(f"{rel}:{node.lineno}")
    assert offenders == []
    assert not (root / "analyze_routing.py").exists()


def test_no_module_under_src_imports_a_cli_script_to_reach_the_loader():
    """The inverted dependency the split removed must not come back."""
    root = _repo_root()
    cli_modules = set()
    for directory in FLAT_SCRIPT_DIRS:
        cli_modules |= {p.stem for p in (root / directory).glob("*.py")}
    # extract_trace.py deliberately re-imports two training entry points; it is
    # not a route to the loader and is listed here so the exemption is visible.
    allowed = {"run_sepia_llama_cl", "run_sepia_trace_llama_cl"}
    offenders = []
    for path in sorted((root / "src").rglob("*.py")):
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            elif isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            for name in names:
                if name in cli_modules and name not in allowed:
                    offenders.append(f"{path.relative_to(root)}:{node.lineno} -> {name}")
    assert offenders == []


def test_every_importer_still_names_a_canonical_home():
    """All import sites survive, and each points at the module that defines it."""
    root = _repo_root()
    seen = {}
    for rel in IMPORTERS:
        path = root / rel
        assert path.is_file(), rel
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            names = {a.name for a in node.names}
            if "_load_embeddings" in names or "routing_report" in names:
                assert node.module in CANONICAL_SOURCES, (rel, node.module)
                seen.setdefault(rel, set()).update(names)
    assert set(seen) == set(IMPORTERS)
    assert seen["entrypoints/run_t5_ablation_routing_test.py"] == {
        "_load_embeddings", "routing_report"
    }


# ------------------------------------------------------------------- layout
@pytest.mark.parametrize("directory", FLAT_SCRIPT_DIRS)
def test_the_script_directories_are_not_packages(directory):
    """An __init__.py here would turn every bare-name sibling import into an error."""
    path = _repo_root() / directory
    assert path.is_dir()
    assert not (path / "__init__.py").exists()


def _imported_root_names(node):
    """Top-level name(s) an import statement binds a lookup against."""
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module.split(".")[0]]
    if isinstance(node, ast.Import):
        return [a.name.split(".")[0] for a in node.names]
    return []


@pytest.mark.parametrize("directory", FLAT_SCRIPT_DIRS)
def test_flat_bare_name_imports_stay_inside_their_own_directory(directory):
    """`python <dir>/x.py` puts only <dir> on sys.path[0].

    A bare-name import of a script that lives in the *other* flat directory would
    therefore resolve under pytest (conftest adds both) and fail in production.
    """
    root = _repo_root()
    here = root / directory
    home = {stem: d for d in FLAT_SCRIPT_DIRS
            for stem in (p.stem for p in (root / d).glob("*.py"))}
    strays = []
    for path in sorted(here.glob("*.py")):
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            for name in _imported_root_names(node):
                if home.get(name, directory) != directory:
                    strays.append(
                        f"{path.relative_to(root)}:{node.lineno} -> {name} "
                        f"(lives in {home[name]}/)"
                    )
    assert strays == []


@pytest.mark.parametrize("directory", FLAT_SCRIPT_DIRS)
def test_flat_scripts_put_the_repo_root_on_sys_path_before_importing_it(directory):
    """The exact break the move creates, and the only thing that catches it statically.

    At the repository root these scripts reached `src.` through sys.path[0] --
    their own directory.  One level down that is no longer true, so any module
    that imports `src.`/`analysis.` at import time must first insert the repo
    root itself.  Get the order wrong and the script dies on line one, hours
    into an offline analysis, with nothing in the suite having noticed.
    """
    root = _repo_root()
    repo_packages = {"src"} | set(FLAT_SCRIPT_DIRS)
    offenders = []
    for path in sorted((root / directory).glob("*.py")):
        tree = ast.parse(path.read_bytes(), filename=str(path))
        inserts = [
            node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "insert"
            and ast.unparse(node.func.value) == "sys.path"
        ]
        first_insert = min(inserts, default=None)
        for node in tree.body:                       # module level only
            if not repo_packages & set(_imported_root_names(node)):
                continue
            if first_insert is None or first_insert > node.lineno:
                offenders.append(f"{path.relative_to(root)}:{node.lineno}")
            break
    assert offenders == []


# -------------------------------------------------- _load_embeddings (0 % → covered)
def _write_cache(root: Path, task: str, split: str, array: np.ndarray) -> Path:
    directory = root / task
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}.npz"
    np.savez(path, embeddings=array)
    return path


def test_load_embeddings_reads_exactly_the_requested_split(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(3, 2)
    b = np.arange(4, dtype=np.float32).reshape(2, 2)
    _write_cache(tmp_path, "alpha", "test", a)
    _write_cache(tmp_path, "beta", "test", b)

    out = loader._load_embeddings(str(tmp_path), ["alpha", "beta"], "test")

    assert sorted(out) == ["alpha", "beta"]
    assert out["alpha"].dtype == np.float32
    np.testing.assert_array_equal(out["alpha"], a)
    np.testing.assert_array_equal(out["beta"], b)


def test_load_embeddings_never_falls_back_to_train(tmp_path):
    """The whole point of the strict loader: a train cache must NOT rescue a test run."""
    _write_cache(tmp_path, "alpha", "train", np.zeros((3, 2), dtype=np.float32))

    with pytest.raises(FileNotFoundError) as excinfo:
        loader._load_embeddings(str(tmp_path), ["alpha"], "test")

    message = str(excinfo.value)
    assert "Missing test.npz for 1/1 requested tasks." in message
    assert "No train-split fallback is allowed." in message
    assert str(tmp_path / "alpha" / "test.npz") in message


def test_load_embeddings_truncates_the_missing_list_after_five(tmp_path):
    tasks = [f"t{i}" for i in range(8)]
    with pytest.raises(FileNotFoundError) as excinfo:
        loader._load_embeddings(str(tmp_path), tasks, "test")
    message = str(excinfo.value)
    assert "Missing test.npz for 8/8 requested tasks." in message
    assert "... and 3 more" in message


def test_load_embeddings_rejects_a_git_lfs_pointer(tmp_path):
    directory = tmp_path / "alpha"
    directory.mkdir()
    (directory / "test.npz").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n"
    )
    with pytest.raises(ValueError, match="only a Git LFS pointer"):
        loader._load_embeddings(str(tmp_path), ["alpha"], "test")


def test_load_embeddings_rejects_a_cache_without_the_embeddings_array(tmp_path):
    directory = tmp_path / "alpha"
    directory.mkdir()
    np.savez(directory / "test.npz", something_else=np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="has no 'embeddings' array"):
        loader._load_embeddings(str(tmp_path), ["alpha"], "test")


@pytest.mark.parametrize("array", [np.zeros((0, 3), np.float32), np.zeros(4, np.float32)])
def test_load_embeddings_rejects_empty_or_rank1(tmp_path, array):
    _write_cache(tmp_path, "alpha", "test", array)
    with pytest.raises(ValueError, match="non-empty rank-2 embeddings"):
        loader._load_embeddings(str(tmp_path), ["alpha"], "test")


def test_load_embeddings_rejects_non_finite_values(tmp_path):
    bad = np.array([[1.0, 2.0], [np.nan, 4.0]], dtype=np.float32)
    _write_cache(tmp_path, "alpha", "test", bad)
    with pytest.raises(ValueError, match="Non-finite embeddings"):
        loader._load_embeddings(str(tmp_path), ["alpha"], "test")


def test_load_embeddings_rejects_a_dimension_mismatch(tmp_path):
    _write_cache(tmp_path, "alpha", "test", np.zeros((2, 3), dtype=np.float32))
    _write_cache(tmp_path, "beta", "test", np.zeros((2, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        loader._load_embeddings(str(tmp_path), ["alpha", "beta"], "test")


# ----------------------------------------------------------- routing_report
class _ScriptedRouter:
    """Routes by lookup, so the triangle arithmetic can be checked exactly."""

    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def route(self, H):
        key = len(self.calls)
        self.calls.append(np.asarray(H).shape)
        return list(self.plan[key]), None


def test_routing_report_splits_misroutes_into_lower_and_upper_triangles():
    tasks = ["a", "b", "c"]
    emb = {t: np.zeros((4, 2), dtype=np.float32) for t in tasks}
    router = _ScriptedRouter({
        0: ["a", "a", "b", "c"],   # true a: 2 correct, 2 to LATER experts (lower)
        1: ["b", "a", "b", "c"],   # true b: 2 correct, 1 earlier (upper), 1 later (lower)
        2: ["c", "c", "a", "b"],   # true c: 2 correct, 2 to EARLIER experts (upper)
    })

    report = loader.routing_report(router, emb, tasks)

    assert report["task_order"] == tasks
    assert report["n_total"] == 12
    assert report["overall_routing_acc"] == pytest.approx(0.5)
    assert report["confusion"] == [[2, 1, 1], [1, 2, 1], [1, 1, 2]]
    assert report["misroute_total"] == 6
    assert report["misroute_rate"] == pytest.approx(0.5)
    assert report["reclaimable_lower_frac"] == pytest.approx(3 / 12)
    assert report["irreducible_upper_frac"] == pytest.approx(3 / 12)
    assert report["reclaimable_of_misroutes"] == pytest.approx(0.5)
    assert report["per_task"] == {t: {"n": 4, "acc": 0.5} for t in tasks}


def test_routing_report_reshapes_a_single_row_task():
    router = _ScriptedRouter({0: ["a"]})
    report = loader.routing_report(router, {"a": np.zeros(3, dtype=np.float32)}, ["a"])
    assert router.calls == [(1, 3)]
    assert report["n_total"] == 1
    assert report["overall_routing_acc"] == pytest.approx(1.0)


def test_routing_report_refuses_a_task_without_embeddings():
    router = _ScriptedRouter({})
    with pytest.raises(ValueError, match="Missing embeddings for requested tasks"):
        loader.routing_report(router, {"a": np.zeros((1, 2), np.float32)}, ["a", "b"])


def test_routing_report_refuses_task_ids_outside_the_scored_order():
    router = _ScriptedRouter({0: ["zzz"]})
    with pytest.raises(ValueError, match="outside the scored order"):
        loader.routing_report(router, {"a": np.zeros((1, 2), np.float32)}, ["a"])


def test_routing_report_is_reachable_through_the_cli_module():
    """`python analysis/routing_report.py` must still reach this code."""
    router = _ScriptedRouter({0: ["a"]})
    through_cli = routing_report_cli.routing_report(
        router, {"a": np.zeros((1, 2), np.float32)}, ["a"]
    )
    assert through_cli["overall_routing_acc"] == pytest.approx(1.0)
    assert json.dumps(through_cli, sort_keys=True)


def test_new_package_has_an_empty_init():
    """L4/R-23: a brand-new __init__.py may not run anything at import time."""
    init = _repo_root() / "src" / "sigroute" / "embeddings" / "__init__.py"
    assert init.is_file()
    assert init.read_bytes() == b""
    assert os.path.getsize(init) == 0
