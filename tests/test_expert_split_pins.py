"""Pins for the src/sigroute/expert/ split (directed_teacher / teacher_forward /
_admissibility / bank) and for the two modules the old adapter fanned out to.

Coverage of this region was measured at 12.3 %, so the existing suite cannot be
trusted to notice a mistake here.  Each test below pins one thing that would
otherwise fail SILENTLY:

1. no name was lost on the way into the split modules, and the one consumer that
   reaches them by ATTRIBUTE -- ``trainer/causal.py:_dr_loss_llama``, which reads
   ``_tf.find_srt_routing_module`` / ``_tf.teacher_logits_via_srt_teacher_weights``
   / ``_dt.directed_reclaim_term`` -- imports the modules that carry them.  A
   missing name there is not an ImportError; DR dies at the first LLaMA step;
2. a patch only reaches code through the patched module's own globals, so the
   patch targets other tests use are the right ones;
3. ``teacher_forward.torch`` IS ``directed_teacher.torch``, i.e. the split did
   not turn ``torch is None`` into dead code;
4. ``expert/bank.py`` stays transformers-free -- the premise
   ``tests/test_directed_reclaimability.py`` relies on when it stubs it away;
5. every heavy module ``src/sigroute/trainer/seq2seq.py`` imports at module level
   is stubbed by that test.  Wave 2A rewired it from one shim import to two real
   ones and widened the stub to match; the day someone rewires it again without
   widening the stub, the test would keep passing while quietly importing the
   real transformers stack, and this pin is what turns that into a red build;
6. the new modules run nothing at import time (L4/R-23, the rule
   ``verify/ast_equiv.py --check-new-module-body`` enforces for the tree);
7. 🔴 a REAL DR round: real router -> real expert bank -> real teacher forward ->
   real loss, asserting the ``[DR] ... M/K old pairs active`` line reports M > 0.
   R-5's worst case is that ``getattr(self.router, "_graph", {})`` falls back to
   ``{}``, every gate closes, DR contributes exactly nothing, and the log line
   still prints happily as ``0/K``.  The negative control at the end reproduces
   that failure on purpose, so the assertion is known to discriminate.
"""
from __future__ import annotations

import ast
import io
import contextlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

import src.sigroute.backbone.t5 as backbone_t5
import src.sigroute.expert._admissibility as admissibility
import src.sigroute.expert.bank as bank
import src.sigroute.expert.directed_teacher as directed_teacher
import src.sigroute.expert.teacher_forward as teacher_forward


def _root() -> Path:
    """Repo root.

    Deliberately a function, not a module-level ``ROOT = ...``: L4/R-23 and
    ``verify/ast_equiv.py --check-new-module-body`` forbid a brand-new module
    from running non-literal statements at import time, and that rule is applied
    to ``tests/`` too.
    """
    return Path(__file__).resolve().parents[1]


DIRECTED_TEACHER_NAMES = [
    "DRConfig",
    "DirectedReclaimController",
    "directed_reclaim_effective_strength",
    "directed_reclaim_term",
    "directed_reclaim_term_restricted",
    "dr_kl_token",
    "kappa_from_token_logprobs",
    "uniform_old_teacher_kd_term",
]
TEACHER_FORWARD_NAMES = [
    "find_routing_state_and_experts",
    "find_srt_routing_module",
    "teacher_logits_via_routing_state",
    "teacher_logits_via_srt_teacher_weights",
]
BANK_NAMES = [
    "MultiExpertLoRALinear",
    "RoutingState",
    "add_task_expert",
    "iter_lora_layers",
    "load_previous_expert",
    "one_hot_routing",
    "save_current_expert",
    "set_current_trainable",
    "set_routing_weights",
]


# ── 1. the split modules own every name they are read for ────────────────────
def test_the_dr_split_lost_no_name():
    """Wave 2A deleted the src/core/directed_reclaimability.py re-export shim.

    The shim's own identity tests went with it; what they were protecting is the
    surface below, so it is asserted directly on the three modules the names
    actually live in.
    """
    for name in DIRECTED_TEACHER_NAMES:
        assert hasattr(directed_teacher, name), name
    for name in TEACHER_FORWARD_NAMES:
        assert hasattr(teacher_forward, name), name
    assert hasattr(admissibility, "should_initialize_training_topology")


def test_causal_trainer_reaches_dr_by_attribute_and_the_attributes_exist():
    """src/sigroute/trainer/causal.py:_dr_loss_llama imports two MODULES and then
    reads names off them: _tf.find_srt_routing_module,
    _tf.teacher_logits_via_srt_teacher_weights, _dt.directed_reclaim_term.

    Attribute style means a missing name is not an ImportError -- DR would die at
    the first LLaMA training step instead, in a run nobody is watching.  Pin both
    halves: which modules that function imports, and that they carry the names.
    """
    tree = ast.parse((_root() / "src/sigroute/trainer/causal.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "_dr_loss_llama")
    imported = {
        f"{n.module}.{a.name}"
        for n in ast.walk(fn) if isinstance(n, ast.ImportFrom) and n.module
        for a in n.names
    }
    assert "src.sigroute.expert.teacher_forward" in imported
    assert "src.sigroute.expert.directed_teacher" in imported
    assert "src.core" not in ast.dump(fn)

    for name in ("find_srt_routing_module", "teacher_logits_via_srt_teacher_weights"):
        assert hasattr(teacher_forward, name), name
    assert hasattr(directed_teacher, "directed_reclaim_term")


def test_the_expert_bank_split_lost_no_name():
    for name in BANK_NAMES:
        assert hasattr(bank, name), name
        assert getattr(bank, name).__module__ == "src.sigroute.expert.bank", name


def test_the_two_halves_of_the_old_adapter_do_not_overlap():
    """Wave 2A deleted src/adapters/t5_sepia_model.py.

    It was a re-export shim over two real modules, and its 12 importers reached
    both halves through one ``M`` alias.  Retiring it meant sending every call
    site to the module that DEFINES the name, which is only unambiguous while
    the two name sets stay disjoint -- if ``expert/bank.py`` ever grew a
    ``frozen_embed`` too, ``backbone.frozen_embed`` and ``expert_bank.frozen_embed``
    would be different functions and half the call sites would silently pick the
    wrong one.  Pin the partition, and pin that the §3.1 backbone half really is
    defined in backbone/t5.py.
    """
    for name in ("_is_t5_attention", "inject_lora", "attach_frozen_encoder",
                 "frozen_embed", "build_sepia_t5"):
        assert getattr(backbone_t5, name).__module__ == "src.sigroute.backbone.t5", name
    # backbone/t5.py imports the two bank names its own code reads; the other
    # seven were re-exported ONLY to feed the shim and went with it.  Anything
    # more here and `backbone.set_routing_weights` would resolve, so a call site
    # left on the wrong alias would keep working instead of failing loudly.
    leaked = set(BANK_NAMES) & set(vars(backbone_t5))
    assert leaked == {"MultiExpertLoRALinear", "RoutingState"}, sorted(leaked)


# ── 2. a patch only reaches code through the patched module's own globals ────
def test_patching_reaches_the_consumer_only_through_its_own_module():
    """The positive half of the pin the deleted shim tests used to carry.

    ``directed_reclaim_term`` calls ``dr_kl_token`` through ITS module globals,
    so ``src.sigroute.expert.directed_teacher`` is the only name a patch can
    intercept.  If the callee were ever re-bound from somewhere else, the
    substitution below would stop taking effect and DR tests would silently
    exercise the real KL instead of the double.
    """
    sentinel = object()
    with patch("src.sigroute.expert.directed_teacher.dr_kl_token", sentinel):
        assert directed_teacher.directed_reclaim_term.__globals__["dr_kl_token"] \
            is sentinel

    with patch("src.sigroute.expert.bank.iter_lora_layers", sentinel):
        assert bank.add_task_expert.__globals__["iter_lora_layers"] is sentinel


# ── 3. the torch guard was not duplicated ────────────────────────────────────
def test_teacher_forward_shares_the_one_torch_guard_binding():
    """teacher_forward.py must import `torch` FROM directed_teacher.py.

    directed_teacher.py binds `torch = None` when the import fails and
    teacher_logits_via_srt_teacher_weights tests `torch is None`.  A plain
    `import torch` in teacher_forward.py would make that branch unreachable and
    would break importability where the old module imported fine.
    """
    assert teacher_forward.torch is directed_teacher.torch
    src = (_root() / "src/sigroute/expert/teacher_forward.py").read_text()
    tree = ast.parse(src)
    plain = [n for n in tree.body
             if isinstance(n, ast.Import) and any(a.name == "torch" for a in n.names)]
    assert not plain, "teacher_forward.py must not import torch directly"

    # ...and the None branch is still live.
    with patch.object(teacher_forward, "torch", None):
        assert teacher_forward.teacher_logits_via_srt_teacher_weights(
            None, None, {}, np.zeros(1, dtype=np.int64), [], object(),
        ) is None


def test_only_one_torch_import_guard_survives_the_split():
    guards = 0
    for name in ("directed_teacher", "teacher_forward", "_admissibility", "bank"):
        tree = ast.parse((_root() / f"src/sigroute/expert/{name}.py").read_text())
        guards += sum(1 for n in tree.body if isinstance(n, ast.Try))
    assert guards == 1, "§2.0 rule 3: exactly one try/except import guard"


# ── 4. bank.py is transformers-free ──────────────────────────────────────────
def test_expert_bank_does_not_import_transformers():
    """tests/test_directed_reclaimability.py stubs transformers away; that only
    stays honest while the expert-side code never needs it."""
    tree = ast.parse((_root() / "src/sigroute/expert/bank.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "transformers" not in imported


# ── 5. the lightweight-trainer stub really covers the trainer's imports ──────
def test_t5_trainer_module_imports_are_all_stubbed_by_the_dr_test():
    """The DR test loads seq2seq.py with a hand-built stub in sys.modules so it
    never drags transformers/T5 in.  That stub only stays honest while it names
    every heavy module the trainer imports at module level.  Wave 2A replaced the
    one ``src.adapters.t5_sepia_model`` import with two -- backbone/t5.py and
    expert/bank.py -- and widened the stub to match; if a later wave rewires it
    again and nobody widens the stub, the REAL module gets imported, the
    "lightweight" premise is gone, and the DR test still passes for the wrong
    reason.  This pin fails instead.

    The path below is the same file the DR test loads by
    ``spec_from_file_location``; the two must not drift apart.
    """
    stubbed = {"src.sigroute.backbone.t5", "src.sigroute.expert.bank"}
    tree = ast.parse((_root() / "src/sigroute/trainer/seq2seq.py").read_text())
    referenced = set()
    for node in tree.body:                       # module level only
        if isinstance(node, ast.Import):
            referenced.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            referenced.add(node.module)
    heavy = {m for m in referenced
             if m.startswith(("src.adapters", "src.sigroute.expert",
                              "src.sigroute.backbone"))}
    assert heavy <= stubbed, f"unstubbed heavy imports: {sorted(heavy - stubbed)}"


# ── 6. brand-new modules are import-time inert ───────────────────────────────
def test_new_expert_modules_run_nothing_at_import_time():
    """Mirror of verify/ast_equiv.py --check-new-module-body (L4/R-23)."""
    for name in ("bank", "teacher_forward", "_admissibility",
                 "base_loss", "geometry_features"):
        tree = ast.parse((_root() / f"src/sigroute/expert/{name}.py").read_text())
        body = [n for n in tree.body
                if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef, ast.Import, ast.ImportFrom))]
        for stmt in body:
            assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant), \
                f"{name}.py runs {ast.dump(stmt)[:80]} at import time"
    assert (_root() / "src/sigroute/expert/__init__.py").stat().st_size == 0


# ── 7. 🔴 a real DR round ────────────────────────────────────────────────────
D, V, TASKS = 16, 32, ("alpha", "beta", "gamma")


def _cloud(seed: int, n: int, dim: int, shift: float = 1.2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, D)).astype(np.float32)
    x[:, dim] += shift
    return x


class _TinyExpertModel(nn.Module):
    """Smallest model that exercises bank.MultiExpertLoRALinear for real."""

    def __init__(self, routing_state):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.q = bank.MultiExpertLoRALinear(nn.Linear(D, D, bias=False),
                                            4, 8.0, 0.0, routing_state)
        self.head = nn.Linear(D, V, bias=False)
        self.routing_state = routing_state

    def forward(self, input_ids=None, **kwargs):
        return self.head(self.q(self.emb(input_ids)))


def _build_router():
    from src.sigroute.router.router import TBDPENRouter
    torch.manual_seed(0)
    router = TBDPENRouter(d=D, shrinkage="ss_diag", deterministic_inference=True,
                          partition_seed=42, device="cpu")
    for i, task in enumerate(TASKS):
        router.add_task(task, _cloud(100 + i, 120, i))
    return router


def _build_model():
    torch.manual_seed(0)
    routing_state = bank.RoutingState()
    model = _TinyExpertModel(routing_state)
    layers = [m for m in model.modules() if isinstance(m, bank.MultiExpertLoRALinear)]
    for slot in range(len(TASKS)):
        bank.add_task_expert(model)
        with torch.no_grad():
            for layer in layers:                       # make the experts distinct
                layer.lora_B[slot].normal_(0.0, 0.4 + 0.3 * slot)
    bank.set_current_trainable(model)
    return model, routing_state


def test_directed_reclaimability_end_to_end_reports_active_pairs():
    router = _build_router()
    cfg = directed_teacher.DRConfig(enabled=True, eta=0.5, tau_g=0.8)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ctrl = directed_teacher.DirectedReclaimController(router, list(TASKS), 2, cfg)
    line = buf.getvalue()

    # R-12 / whitelist §3.0: measure_cost.py:39-42 greps the tag and
    # run_gpu_dr_analysis.sh:178-181 sed-parses this exact sentence.
    assert "[DR]" in line and "old pairs active" in line, line
    assert "task=gamma (idx 2):" in line, line
    n_active = sum(ctrl.active.values())
    assert n_active > 0, f"DR gate closed for every pair -- silently off? {line}"
    assert f"{n_active}/2 old pairs active" in line, line
    assert ctrl.any_active

    teacher_slot, b_prox = ctrl.assign_teacher(_cloud(900, 8, 2))
    assert (teacher_slot >= 0).any()
    assert np.all((b_prox >= 0.0) & (b_prox <= 1.0))

    model, routing_state = _build_model()
    found_state, n_experts = teacher_forward.find_routing_state_and_experts(model)
    assert found_state is routing_state and n_experts == len(TASKS)

    inputs = {"input_ids": torch.randint(0, V, (8, 6))}
    labels = inputs["input_ids"].clone()
    student = model(**inputs)
    teacher = teacher_forward.teacher_logits_via_routing_state(
        lambda m, inp: (m(**inp), None), model, inputs,
        torch.from_numpy(teacher_slot), routing_state, n_experts,
    )
    assert teacher is not None
    assert routing_state.weights is None, "routing_state was not restored"
    assert (teacher - student).abs().max().item() > 0, \
        "teacher forward never applied the one-hot -- DR would distil the student"

    s = student[..., :-1, :].contiguous()
    t = teacher[..., :-1, :].contiguous()
    shifted = labels[..., 1:].contiguous()
    mask = shifted.ne(-100)
    gold = torch.log_softmax(t.float(), -1).gather(
        -1, shifted.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    gate = torch.from_numpy((teacher_slot >= 0).astype(np.float32))
    term = directed_teacher.directed_reclaim_term(
        s, t, gold, mask, gate, torch.from_numpy(b_prox), cfg)
    assert torch.isfinite(term) and float(term.detach()) > 0.0


def test_admissibility_reads_only_the_stored_marginals(capsys):
    """The appendix's teacher-admissibility claim, pinned at the code level.

    g_ut is defined as a function of the stored signatures alone -- "it uses no
    expert weights, no training batch, and no test data" -- so a router carrying
    only _stats must reproduce the admissibility decisions of the full router
    exactly.  In particular the topology graph must NOT enter: it keeps only
    each component's topology_k nearest neighbours, which would make w a
    function of that truncation rather than of the marginals.

    This replaces an earlier pin asserting the opposite (that a router without
    _graph silently disabled DR).  That contract was the implementation's, not
    the paper's, and the paper is the specification.
    """
    router = _build_router()

    class _StatsOnlyRouter:
        _stats = router._stats
        _expert_ids = router._expert_ids
        route_debug = router.route_debug

    cfg = directed_teacher.DRConfig(enabled=True, tau_g=0.8)
    full = directed_teacher.DirectedReclaimController(router, list(TASKS), 2, cfg)
    bare = directed_teacher.DirectedReclaimController(
        _StatsOnlyRouter(), list(TASKS), 2, cfg)
    capsys.readouterr()

    assert bare.overlap == full.overlap
    assert bare.active == full.active
    for u, g in bare.overlap.items():
        assert 0.0 <= g <= 1.0, (u, g)


def test_admissibility_is_zero_without_the_stored_signatures(capsys):
    """Negative control: proves the assertion above discriminates.

    _g_ut reads self.router._stats.  Strip that and every pair scores 0.0, so
    every gate closes and DR contributes nothing, while the log line still
    prints as 0/K.
    """
    router = _build_router()

    class _NoStatsRouter:
        _stats: dict = {}
        _expert_ids = router._expert_ids
        route_debug = router.route_debug

    cfg = directed_teacher.DRConfig(enabled=True, tau_g=0.8)
    ctrl = directed_teacher.DirectedReclaimController(_NoStatsRouter(), list(TASKS), 2, cfg)
    out = capsys.readouterr().out
    assert sum(ctrl.active.values()) == 0
    assert not ctrl.any_active
    assert "0/2 old pairs active" in out, out


def test_route_debug_keys_the_controller_depends_on_are_unchanged():
    """R-14b: anchor_logits / task_id_list are a data interface, not a synonym."""
    router = _build_router()
    dbg = router.route_debug(_cloud(901, 4, 1))
    for key in ("anchor_logits", "task_id_list", "task_ids", "nearest_task", "n_tasks"):
        assert key in dbg, key
    assert list(dbg["task_id_list"]) == list(TASKS)
