"""Pins for the two review-driven ablation knobs added on top of the frozen method.

Both knobs are *opt-in* and both are one typo away from being invisible, which is
why they are pinned here rather than left to the runners that will use them:

1. ``dr_kl_token(direction=...)`` -- reviewer #1 asks why the DR term uses
   D_KL(f_u* || f_t) rather than the reverse.  The reverse is now available, but
   the published direction MUST remain the default and must remain bit-identical
   to the pre-ablation expression: if the default silently changed, every DR
   number already in the paper would stop reproducing, and nothing else in the
   suite would notice (the loss is a scalar nobody diffs).  The failure mode in
   the other direction is just as quiet: a runner that misspells the direction
   and silently falls back to the default would produce a "reverse KL" row that
   is a copy of the main row.  Hence: exact equality for the default, an
   independent hand computation for BOTH directions, a fixture chosen so the two
   directions are far apart (an asymmetry assertion on a near-symmetric fixture
   proves nothing), and ValueError -- never a fallback -- for anything else.

2. ``ROUTER_PRESETS["statistical_k3"|"statistical_k10"]`` -- reviewer #1 asks for
   K_max sensitivity.  A K ladder only answers that question while K is the ONLY
   thing that differs between the rungs, so the comparison below is over
   ``dataclasses.asdict`` minus ``name``/``K``; editing one preset later (a new
   shrinkage, a different partition seed) fails here instead of producing a
   "K sensitivity" curve that also moved another layer.

NOT covered here: that a run actually launched with the reverse direction trains
differently end to end (that needs a GPU), and that the T5/LLaMA trainers parse
their env var / CLI flag at runtime.  The wiring tests below are AST-level only
-- they prove the name reaches the DRConfig constructor, not that the resulting
run converges.
"""
from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path

import pytest
import torch

from src.sigroute.ablation.config import (
    ABLATION_ROWS,
    ROUTER_CONTROL_ROWS,
    ROUTER_PRESETS,
)
from src.sigroute.expert.directed_teacher import (
    DRConfig,
    directed_reclaim_term,
    dr_kl_token,
)


# Asymmetric on purpose: at (0, 0) the teacher is nearly one-hot while the
# student is uniform, so KL(teacher || student) and KL(student || teacher)
# disagree by O(1) rather than by rounding.  Literal lists (not tensors) keep
# this module import-time inert -- the rule verify/ast_equiv.py
# --check-new-module-body applies to brand-new modules, tests included.
STUDENT_LOGITS = [
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    [[-1.0, 0.5, 2.0], [0.3, 0.3, 0.3]],
]
TEACHER_LOGITS = [
    [[3.0, -2.0, 0.0], [4.0, -3.0, 0.0]],
    [[0.7, -0.7, 0.1], [2.5, -1.0, 0.0]],
]
# Row 1 masks its second position, so the token average also exercises the
# per-sample denominator (2 positions vs 1).
MASK = [[True, True], [True, False]]

K_LADDER = {
    "statistical_k1": 1,
    "statistical_k3": 3,
    "statistical_k5": 5,
    "statistical_k10": 10,
}


def _softmax(logits: list[float]) -> list[float]:
    shift = max(logits)
    exps = [math.exp(v - shift) for v in logits]
    total = sum(exps)
    return [e / total for e in exps]


def _hand_kl(p_logits: list[list[list[float]]],
             q_logits: list[list[list[float]]],
             mask: list[list[bool]]) -> list[float]:
    """Token-averaged KL(p || q) per sample, computed in plain Python.

    Deliberately written with ``math`` and explicit loops instead of torch: a
    reference that reuses ``log_softmax`` could share a bug with the code under
    test, and the point of this file is to catch exactly that.
    """
    out = []
    for row_p, row_q, row_m in zip(p_logits, q_logits, mask):
        total = 0.0
        n = 0
        for pos_p, pos_q, keep in zip(row_p, row_q, row_m):
            if not keep:
                continue
            p = _softmax(pos_p)
            q = _softmax(pos_q)
            total += sum(pi * (math.log(pi) - math.log(qi)) for pi, qi in zip(p, q))
            n += 1
        out.append(total / max(n, 1))
    return out


def _tensors():
    return (
        torch.tensor(STUDENT_LOGITS, dtype=torch.float32),
        torch.tensor(TEACHER_LOGITS, dtype=torch.float32),
        torch.tensor(MASK, dtype=torch.bool),
    )


def _repo_root() -> Path:
    """Repo root.

    A function, not a module-level constant: L4/R-23 (verify/ast_equiv.py
    --check-new-module-body) forbids a brand-new module from running non-literal
    statements at import time, and that rule covers tests/ too.
    """
    return Path(__file__).resolve().parents[1]


# ── 1. the default direction is the published one, unchanged ─────────────────
def test_default_direction_is_the_published_objective():
    assert DRConfig().kl_direction == "teacher_student"


def test_default_call_is_bit_identical_to_explicit_teacher_student():
    """Three-positional-argument calls are the pre-ablation call shape.

    ``torch.equal`` (not ``assert_close``): the claim is that the default branch
    was not restructured, so the last bits must match, not merely the value.
    """
    student, teacher, mask = _tensors()
    default = dr_kl_token(student, teacher, mask)
    explicit = dr_kl_token(student, teacher, mask, direction="teacher_student")
    assert torch.equal(default, explicit)


def test_default_matches_hand_computed_teacher_student_kl():
    student, teacher, mask = _tensors()
    expected = torch.tensor(_hand_kl(TEACHER_LOGITS, STUDENT_LOGITS, MASK),
                            dtype=torch.float32)
    torch.testing.assert_close(dr_kl_token(student, teacher, mask), expected,
                               rtol=1e-5, atol=1e-6)


# ── 2. the reverse direction is the reverse, and is visibly different ────────
def test_student_teacher_matches_hand_computed_reverse_kl():
    student, teacher, mask = _tensors()
    expected = torch.tensor(_hand_kl(STUDENT_LOGITS, TEACHER_LOGITS, MASK),
                            dtype=torch.float32)
    reverse = dr_kl_token(student, teacher, mask, direction="student_teacher")
    torch.testing.assert_close(reverse, expected, rtol=1e-5, atol=1e-6)


def test_the_two_directions_disagree_on_this_fixture():
    """The fixture has to discriminate, or the test above proves nothing.

    Assert a floor on the gap for EVERY sample rather than mere inequality: with
    a symmetric fixture both directions coincide and a ``!=`` assertion would
    silently become vacuous, and a max-only assertion would still pass if one of
    the two rows had gone symmetric.
    """
    student, teacher, mask = _tensors()
    forward = dr_kl_token(student, teacher, mask)
    reverse = dr_kl_token(student, teacher, mask, direction="student_teacher")
    assert float((forward - reverse).abs().min()) > 0.25


# ── 3. an unknown direction fails loudly instead of falling back ─────────────
def test_unknown_direction_raises_value_error():
    student, teacher, mask = _tensors()
    for bad in ("reverse", "TEACHER_STUDENT", "", "student-teacher"):
        with pytest.raises(ValueError):
            dr_kl_token(student, teacher, mask, direction=bad)


def test_direction_is_keyword_only():
    """A fourth positional argument must not become the direction.

    Every existing call site passes three positionals; keyword-only keeps a
    future ``dr_kl_token(s, t, mask, something)`` from silently reinterpreting an
    argument as the KL direction.
    """
    student, teacher, mask = _tensors()
    with pytest.raises(TypeError):
        dr_kl_token(student, teacher, mask, "student_teacher")


# ── 4. the config field reaches the loss term ────────────────────────────────
def test_directed_reclaim_term_threads_the_configured_direction():
    student, teacher, mask = _tensors()
    gold_logp = torch.log_softmax(teacher.float(), dim=-1)[..., 0]
    gate = torch.tensor([1.0, 1.0])
    b_prox = torch.tensor([0.5, 0.25])

    default_cfg = DRConfig(eta=0.5)
    reverse_cfg = DRConfig(eta=0.5, kl_direction="student_teacher")

    def _expected(cfg, kl):
        kappa = torch.exp(
            (gold_logp * mask.to(gold_logp.dtype)).sum(dim=1)
            / mask.to(gold_logp.dtype).sum(dim=1).clamp_min(1.0)
        ).clamp(0.0, 1.0)
        return cfg.eta * (gate * b_prox * kappa * kl).sum() / gate.sum()

    forward_kl = dr_kl_token(student, teacher, mask)
    reverse_kl = dr_kl_token(student, teacher, mask, direction="student_teacher")

    torch.testing.assert_close(
        directed_reclaim_term(student, teacher, gold_logp, mask, gate, b_prox, default_cfg),
        _expected(default_cfg, forward_kl),
    )
    torch.testing.assert_close(
        directed_reclaim_term(student, teacher, gold_logp, mask, gate, b_prox, reverse_cfg),
        _expected(reverse_cfg, reverse_kl),
    )
    assert not torch.equal(
        directed_reclaim_term(student, teacher, gold_logp, mask, gate, b_prox, default_cfg),
        directed_reclaim_term(student, teacher, gold_logp, mask, gate, b_prox, reverse_cfg),
    )


def _dr_config_keywords(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keywords: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "DRConfig"):
            keywords.update(kw.arg for kw in node.keywords if kw.arg)
    return keywords


def test_both_trainers_build_dr_config_with_the_direction():
    """AST pin: the trainers must PASS the field, not rely on the dataclass default.

    A trainer that never passes ``kl_direction`` would accept the env var / CLI
    flag and train the published direction anyway -- a run that looks like an
    ablation and is not one.
    """
    root = _repo_root()
    seq2seq = root / "src/sigroute/trainer/seq2seq.py"
    causal = root / "src/sigroute/trainer/causal.py"
    assert "kl_direction" in _dr_config_keywords(seq2seq)
    assert "kl_direction" in _dr_config_keywords(causal)
    assert "TBDPEN_T5_DR_KL_DIRECTION" in seq2seq.read_text(encoding="utf-8")


def test_t5_trainer_refuses_the_reverse_direction_in_restricted_mode():
    """AST pin: the one combination where the knob is accepted but never read.

    ``mode="restricted"`` routes to ``directed_reclaim_term_restricted``, which
    deliberately has no direction switch (see the comment above it). Without a
    guard, TBDPEN_T5_DR_KL_DIRECTION=student_teacher plus
    TBDPEN_T5_DR_MODE=restricted launches, logs the reverse direction in the
    ``[DR] enabled`` line, and produces a row byte-identical to the published
    one. Constructing a T5SepiaTrainer needs a model, so the guard is pinned
    structurally: some ``if`` whose test mentions BOTH names must raise.

    NOT covered: that the message is accurate, or that the ``full``-mode pair
    still runs -- neither is reachable without a GPU.
    """
    tree = ast.parse(
        (_repo_root() / "src/sigroute/trainer/seq2seq.py").read_text(encoding="utf-8")
    )
    guards = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(isinstance(stmt, ast.Raise) for stmt in node.body)
        and "kl_direction" in ast.unparse(node.test)
        and "mode" in ast.unparse(node.test)
    ]
    assert guards, (
        "seq2seq.py must refuse kl_direction != 'teacher_student' when the DR mode "
        "is not 'full'; no raising `if` mentions both kl_direction and mode"
    )


def test_llama_entrypoint_forwards_the_direction_to_the_expert_config():
    tree = ast.parse(
        (_repo_root() / "entrypoints/run_sepia_trace_llama_cl.py").read_text(encoding="utf-8")
    )
    keywords: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "TBDPENExpertConfig"):
            keywords.update(kw.arg for kw in node.keywords if kw.arg)
    assert "dr_kl_direction" in keywords


# ── 5. the K_max ladder moves K and nothing else ─────────────────────────────
def _preset_body(name: str) -> dict:
    fields = dataclasses.asdict(ROUTER_PRESETS[name])
    return {k: v for k, v in fields.items() if k not in ("name", "K")}


def test_statistical_k_ladder_exists_with_the_requested_k_values():
    for name, k in K_LADDER.items():
        preset = ROUTER_PRESETS[name]
        assert preset.K == k, name
        assert preset.name == name


def test_statistical_k_ladder_differs_only_in_k():
    """Compare whole dataclass bodies, not a hand-picked list of fields.

    ``asdict`` minus ``name``/``K`` fails the day someone edits one rung only --
    which is exactly the mistake that would turn a K_max sensitivity curve into
    a two-variable comparison nobody can interpret.
    """
    base = _preset_body("statistical_k5")
    for name in K_LADDER:
        assert _preset_body(name) == base, name


def test_the_new_rungs_do_not_enter_the_published_suites():
    """Default preservation: ``--ablation all`` must be unaffected."""
    for name in ("statistical_k3", "statistical_k10"):
        assert name not in ABLATION_ROWS
        assert name not in ROUTER_CONTROL_ROWS
    assert list(ROUTER_CONTROL_ROWS) == [
        "statistical_k5", "gaussian_k5", "student_k5_no_shrinkage",
        "proper_logistic", "ocrg_observed_only", "ocrg_stability_only",
        "ocrg_no_trust_region", "ocrg_full",
    ]
