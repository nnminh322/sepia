"""Pins for the Đợt 8 move of trainer/ backbone/ data/ evaluation/.

Coverage of this region was measured at 5.9 % -- the lowest in the project -- so
nothing here can be trusted to fail on its own.  Every test below pins one thing
that would otherwise break SILENTLY:

1. every moved surface is intact and really lives in its new module (checked by
   ``__module__``, not by import success), and no re-export shim has come back;
2. 🔴 R-24 -- ``TRACE_TASK_METRICS`` still carries the 15 Long Sequence tasks on
   ``accuracy`` under EVERY import order, checked in fresh interpreters that
   import only one of the two paths.  ``trace_metrics.py`` was moved WHOLE and
   deliberately NOT split, so the ``update()`` side effect can never land in a
   module that is not always imported;
3. 🔴 R-6 / R-7 -- the three files that carry ``__file__``-relative anchors did
   NOT move, and ``rouge/`` is still resolvable from where they sit.  Moving any
   of them changes what ``parents[N]`` resolves to; for ``metrics_text.py``
   that silently swaps every ROUGE-L number in the paper for an unstemmed one;
4. ⛔ R-8b / L10 -- the GQA patch lands.  ``sitecustomize.py`` assigns
   ``LlamaAttention`` onto the REAL module namespace of
   ``src/sigroute/backbone/llama.py``; a stale path or a re-export shim would put
   that assignment somewhere the code never reads, and LLaMA-3 would run the
   wrong attention with no error and no warning.  Checked by starting a real
   interpreter, with the unset case as the negative control;
5. the brand-new packages are import-time inert and their ``__init__.py`` are
   empty (L4/R-23).
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest


def _root() -> Path:
    """Repo root.  A function, not a module-level constant: L4/R-23."""
    return Path(__file__).resolve().parents[1]


# ── 1. every moved surface is where it says it is ────────────────────────────
# Wave 2A deleted the last re-export shim (src/adapters/t5_sepia_model.py), so
# there is no longer a second path an object could be reached through and no
# shim/implementation pair left to diverge.  What the shim table was really
# guarding -- that the named surface survived the move intact and that the code
# genuinely lives in the new module rather than being re-exported from the old
# one -- is asserted directly on the destination modules instead.
MOVED: dict[str, tuple[str, ...]] = {
    "src.sigroute.backbone.t5": (
        "_is_t5_attention", "inject_lora", "attach_frozen_encoder",
        "frozen_embed", "build_sepia_t5",
    ),
    "src.sigroute.expert.bank": (
        "MultiExpertLoRALinear", "RoutingState", "add_task_expert",
        "iter_lora_layers", "load_previous_expert", "one_hot_routing",
        "save_current_expert", "set_current_trainable", "set_routing_weights",
    ),
}


def test_every_moved_surface_survived_the_move():
    import importlib

    for module, names in MOVED.items():
        impl = importlib.import_module(module)
        for name in names:
            assert hasattr(impl, name), f"{module}.{name} vanished"


def test_moved_callables_report_their_new_home():
    """``__module__`` proves the code really moved instead of being re-exported."""
    import importlib

    for module, names in MOVED.items():
        impl = importlib.import_module(module)
        for name in names:
            obj = getattr(impl, name)
            if callable(obj) and hasattr(obj, "__module__"):
                assert obj.__module__ == module, f"{module}:{name} -> {obj.__module__}"


# ── 2. 🔴 R-24: the metric table survives every import order ─────────────────
LONG_SEQUENCE_TASKS = (
    "mnli", "cb", "wic", "copa", "qqp", "boolq", "rte", "imdb", "yelp",
    "amazon", "sst2", "dbpedia", "agnews", "multirc", "yahoo",
)

_R24_PROBE = """
import sys
sys.path.insert(0, {root!r})
from {module} import TRACE_TASK_METRICS as M
assert M["mnli"] == "accuracy", ("mnli", M.get("mnli"))
assert M["yahoo"] == "accuracy", ("yahoo", M.get("yahoo"))
missing = [t for t in {tasks!r} if M.get(t) != "accuracy"]
assert not missing, missing
assert M["MeetingBank"] == "rouge-L"
print("OK", len(M))
"""


def _run_probe(module: str) -> str:
    code = _R24_PROBE.format(root=str(_root()), module=module,
                             tasks=LONG_SEQUENCE_TASKS)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, cwd=str(_root()))
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_r24_metric_table_holds_when_only_the_new_module_is_imported():
    assert _run_probe("src.sigroute.evaluation.metrics_trace").startswith("OK")


def test_r24_update_call_sits_in_the_same_module_as_both_dicts():
    """The bomb is only defused while the side effect cannot be orphaned.

    ``TRACE_TASK_METRICS.update(LONG_SEQUENCE_TASK_METRICS)`` runs at import
    time.  If a future wave splits this file and the ``update()`` lands in a
    module that is not always imported, the 15 Long Sequence tasks fall through
    to the ROUGE-L default in ``evaluate_task`` and every O3/O4 table is wrong,
    with no exception.  Pin: both dicts and the call are one module body.
    """
    path = _root() / "src/sigroute/evaluation/metrics_trace.py"
    tree = ast.parse(path.read_text())
    defines = {"TRACE_TASK_METRICS": False, "LONG_SEQUENCE_TASK_METRICS": False}
    updates = 0
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in defines:
                    defines[tgt.id] = True
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if (isinstance(fn, ast.Attribute) and fn.attr == "update"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "TRACE_TASK_METRICS"):
                updates += 1
    assert all(defines.values()), defines
    assert updates == 1, f"expected exactly one import-time update(), got {updates}"


# ── 3. 🔴 R-6 / R-7: the anchor-bearing files carry the right depth ──────────
ANCHORED = {
    "src/sigroute/evaluation/metrics_text.py": (
        "Path(__file__).resolve().parents[3]",
        "Path(__file__).resolve().parents[4]",
    ),
    "src/sigroute/evaluation/rescore.py": (
        "os.path.dirname(os.path.abspath(__file__))",
    ),
    "src/sigroute/trainer/causal_sgwi.py": (
        "os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))",
    ),
}


def test_files_carrying_file_relative_anchors_carry_the_depth_of_where_they_sit():
    """R-7: these three cannot move without changing what ``parents[N]`` resolves to.

    ``metrics_text.py:12`` climbs 3 levels to reach the repo root and find the
    vendored ``rouge/``; ``:18`` climbs 4 to reach ``../new_gainlora/src``.  One
    level off in either direction and both indices are wrong -- and being wrong
    only *prints* a warning (R-6), after which every ROUGE-L number in the paper
    changes.
    ``causal_sgwi.py:542`` has the same shape, one level deeper: ``dirname`` x4.
    """
    for rel, exprs in ANCHORED.items():
        path = _root() / rel
        assert path.is_file(), f"{rel} moved -- update the parents[N] indices too"
        src = path.read_text()
        for expr in exprs:
            assert expr in src, f"{rel}: anchor {expr!r} changed"


def test_vendored_rouge_is_reachable_from_where_metrics_text_sits():
    """The anchor is only correct if it lands on a directory containing rouge/."""
    anchor = (_root() / "src/sigroute/evaluation/metrics_text.py").resolve().parents[3]
    assert (anchor / "rouge" / "rouge_scorer.py").is_file(), anchor

    from src.sigroute.evaluation import metrics_text as bm

    assert bm.rouge_scorer is not None, "R-6: silent unstemmed fallback"
    assert Path(bm.rouge_scorer.__file__).parent.name == "rouge"


# ── 4. ⛔ R-8b / L10: the GQA patch really lands, and there is no shim ───────
_GQA_PROBE = """
import sys
import src.sigroute.backbone.llama as lg
import src.sigroute.backbone.llama3 as lg3
assert "sitecustomize" in sys.modules, "sitecustomize was not loaded at startup"
print("PATCHED" if lg.LlamaAttention is lg3.LlamaAttentionGQA else "UNPATCHED")
"""


def _gqa_probe(use_gqa: bool) -> str:
    import os

    env = dict(os.environ, PYTHONPATH=str(_root()), PYTHONDONTWRITEBYTECODE="1")
    env.pop("SEPIA_USE_GQA", None)
    if use_gqa:
        env["SEPIA_USE_GQA"] = "1"
    out = subprocess.run([sys.executable, "-c", _GQA_PROBE], capture_output=True,
                         text=True, cwd=str(_root()), env=env)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def test_gqa_patch_lands_on_the_real_module_namespace():
    """sitecustomize.py assigns LlamaAttention onto these module namespaces BY NAME.

    Two ways this dies without a symptom: the module moves and sitecustomize is
    not updated (the import raises, gets swallowed, and only the FAILED line
    prints -- into a log nobody reads), or someone leaves a re-export shim behind
    and the assignment lands on the shim while the fork's ``LlamaDecoderLayer``
    keeps reading its own global.  Either way LLaMA-3-8B silently runs MHA with
    rope_theta=10000.

    So this does not check text: it starts a real interpreter the way
    run_sepia_trace_llama3_cl.sh does (SEPIA_USE_GQA=1 + repo root on PYTHONPATH)
    and asserts the identity that has to hold afterwards.  The unset case is the
    negative control -- without it, a probe that always says PATCHED would pass.
    """
    assert _gqa_probe(use_gqa=True) == "PATCHED"
    assert _gqa_probe(use_gqa=False) == "UNPATCHED"


def _launcher_pythonpath(script: str) -> str:
    """First PYTHONPATH entry the launcher actually exports, read off an xtrace."""
    root = _root()
    out = subprocess.run(["bash", "-x", str(root / "scripts" / script), "--help"],
                         capture_output=True, text=True, cwd=str(root))
    exports = [line.split("PYTHONPATH=", 1)[1]
               for line in out.stderr.splitlines()
               if line.startswith("+ export PYTHONPATH=")]
    assert exports, f"{script} exported no PYTHONPATH\n{out.stderr[-2000:]}"
    return exports[-1].split(":", 1)[0]


@pytest.mark.parametrize("script", ["run_sepia_trace_llama3_cl.sh",
                                    "run_sepia_trace_llama3_eval.sh"])
def test_the_llama3_launchers_export_the_directory_sitecustomize_lives_in(script):
    """The half of the GQA chain _gqa_probe cannot see, and the one that moved.

    _gqa_probe hard-codes the repo root as PYTHONPATH, so it proves the patch
    works *given* the right PYTHONPATH -- it would stay green if the launcher
    exported the wrong directory.  That is not hypothetical: the launchers moved
    into scripts/ in this wave, and `${SCRIPT_DIR}` there is scripts/, which
    holds no sitecustomize.py.  Python does not complain about that; it silently
    picks up the interpreter's own sitecustomize (miniconda ships one), prints
    nothing, and LLaMA-3 runs MHA with rope_theta=10000.
    """
    exported = _launcher_pythonpath(script)
    assert exported == str(_root()), exported
    assert (Path(exported) / "sitecustomize.py").is_file()


def test_gainlora_attention_modules_are_unshimmed():
    for rel in ("src/sigroute/backbone/llama.py", "src/sigroute/backbone/llama3.py"):
        path = _root() / rel
        assert path.is_file(), f"{rel} moved -- sitecustomize.py would break"
        assert path.stat().st_size > 5000, f"{rel} looks like a shim now"
    assert not (_root() / "src/adapters").exists(), "the old path is back"

    site = (_root() / "sitecustomize.py").read_text()
    assert "src.sigroute.backbone.llama" in site
    assert "src.sigroute.backbone.llama3" in site


# ── 5. the brand-new packages are inert ──────────────────────────────────────
def test_new_packages_have_empty_init_files():
    for pkg in ("backbone", "data", "evaluation", "trainer"):
        init = _root() / "src/sigroute" / pkg / "__init__.py"
        assert init.stat().st_size == 0, init


def test_no_re_export_shim_came_back():
    """Wave 2A removed every re-export shim; keep the second tree from regrowing.

    A shim is two import paths to one object, and the failure it invites is
    silent: a patch, a monkeypatch or a module-level rebind lands on whichever
    namespace the writer happened to name, while the code keeps reading the
    other.  The directories below are the ones that held them.
    """
    for gone in ("src/core", "src/adapters/t5_sepia_model.py"):
        assert not (_root() / gone).exists(), f"{gone} is back"
