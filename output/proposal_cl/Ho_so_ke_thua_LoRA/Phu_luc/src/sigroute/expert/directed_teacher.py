"""Directed teacher regularization (code name: DR) -- main.tex "Competition-Aware
Training of the New Expert" (Eq. 9-11, main.tex L362-454).

The identifiers below still spell the working name "directed reclaimability";
the paper calls the mechanism directed teacher regularization.

Moved VERBATIM from ``src/core/directed_reclaimability.py`` (Đợt 7,
REFACTOR_PLAN §2.1c / §7.1).  ``src/core/directed_reclaimability.py`` is now a
re-export shim, so its 6 importers keep resolving the SAME objects.

WHY THE MODULE MOVED AS ONE UNIT INSTEAD OF BEING SPLIT FIVE WAYS
-----------------------------------------------------------------
§2.1c asked for five destinations.  Only three of them are reachable without
breaking a harder rule, and the arithmetic is the same one that forced Đợt 6 to
move ``tbdpen_router.py`` whole:

  * ``try: import torch / except: torch = None`` (below) is a module-level
    ``ast.Try``.  ``verify/ast_equiv.py --check-new-module-body`` (L4/R-23)
    forbids a brand-new module from running anything but literal constants at
    import time, so the guard can only live in a module that already existed --
    i.e. in the moved body of this one.  §2.0 rule 3 then keeps every consumer
    that needs the *fallback* semantics reading THIS binding
    (``teacher_forward.py`` imports ``torch`` from here rather than importing it
    itself, which would turn ``torch is None`` at
    ``teacher_logits_via_srt_teacher_weights`` into dead code and would make the
    module unimportable on a torch-less box).
  * ``DRConfig.tau_g`` / ``.kappa_floor`` / ``.temp``, ``_g_ut``, ``_prepare``,
    ``any_active``, the κ-floor veto inside ``directed_reclaim_term``, and the
    ``assign_teacher_random`` / ``assign_teacher_ungated`` controls are dataclass
    FIELDS and METHODS.  §2.0 rule 2 allows only free functions and independent
    classes to move; a method can only be relocated through a mixin, and L9
    forbids mixins (changing the MRO changes runtime and no probe measures it).
    They therefore stay on ``DRConfig`` / ``DirectedReclaimController`` here.
    ``expert/_admissibility.py`` documents that and owns the one admissibility
    symbol that IS a free function.

WHAT MUST NOT CHANGE IN THIS FILE (R-12 / R-14b, whitelist §3.0)
---------------------------------------------------------------
  * the ``[DR]`` log tag and the exact string
    ``"task=… (idx N): M/K old pairs active"`` -- ``measure_cost.py:39-42``
    greps the tag and ``run_gpu_dr_analysis.sh:178-181`` ``sed``-parses the
    sentence and ``exit 1``s when it does not match;
  * the ``route_debug`` keys ``anchor_logits`` / ``task_id_list``, which
    ``tests/test_directed_reclaimability.py:35,38`` hard-codes in its fixture;
  * the ``getattr(router, "_expert_ids", [])`` / ``getattr(self.router,
    "_graph", {})`` field names (R-5).  Both defaults fail SILENTLY: ``{}`` makes
    ``_g_ut`` return 0.0 for every pair, every gate closes, and the log still
    prints ``0/N old pairs active``.  ``tests/test_expert_split_pins.py`` runs a
    real router + controller and asserts the count is > 0 for exactly that
    reason.

Original module docstring follows.

Self-contained, opt-in expert-side mechanism. When a query of an OLD task ``u``
is misrouted onto the NEWER, still-trainable expert ``t`` (u < t, the lower
triangle of the arrival-ordered interference matrix), we teach ``t`` to imitate
the frozen sibling expert ``u`` on the contested boundary, so the misroute costs
less at the output. The reverse direction (t -> frozen u) is not fixable from the
expert side and is left to the router.

Design goals (kept deliberately non-invasive):
  * everything lives in this file + a few guarded hooks behind a config flag;
  * pure geometry/gate/loss helpers are model-agnostic and unit-tested;
  * the teacher forward reuses the existing per-sample routing mechanism (for the
    T5 multi-expert LoRA, a one-hot ``routing_state.weights`` selects expert u*),
    so no new forward path is added to the backbone.

The loss term added to the current expert (only where all three gates open):

    L_DR = eta * mean_i [ 1[u* in A_t] *
                          b_prox(x_i) * kappa(x_i) * KL_tok(f_{u*} || f_t)(x_i) ]

Of the three gates, only kappa and the competition proxy have a counterpart in
the paper (main.tex "Competition-Aware Training of the New Expert", Eq. 10-11).
The pair admissibility gate is IMPLEMENTATION-ONLY -- neither ``g_ut`` nor
``A_t`` appears in main.tex or supplementary.tex, so do not cite an equation
number for them:
  * g_ut = sum_m pi_{t,m} max_j w_{(u,j),(t,m)}  -- the share of current-task
    signature mass whose components overlap some component of old task u in the
    stored overlap graph (implementation-only, not in the paper);
  * A_t = {u < t : g_ut >= tau_g}  -- the admissible teacher set built from it
    (implementation-only, not in the paper);
  * kappa = per-token geometric mean of the teacher's probability on the gold
    answer -- the paper's gold-label support proxy kappa_{tu*}
    (supplementary.tex "Directed-Regularization Details").  This is NOT the
    whole-sequence probability, which collapses to 0 for long outputs and would
    silently disable the gate.

The controller deliberately reads only the stored router signature/graph and the
current task batch. It never consumes cached embeddings from an old task. This is
important for the strict signature-only continual protocol used by SigRoute.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:  # torch is only needed for the loss term / teacher forward, not the gates
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class DRConfig:
    enabled: bool = False
    eta: float = 0.5
    # Teacher-admissibility threshold of the appendix ("Teacher admissibility").
    # u* is the argmax of S_u over ALL u < t; its supervision is used only where
    # g_{u*,t} >= tau_g.  0.0 admits every previous task and recovers the
    # unrestricted objective of Eq. (10)-(11); 0.8 is the reported method.
    tau_g: float = 0.8
    kappa_floor: float = 0.0
    max_teacher_samples: int = 0  # 0 = all gated samples; >0 caps per-batch teacher forwards
    log: bool = True
    # DR-v2: "restricted" distills the teacher's RENORMALIZED answer distribution
    # over the teacher task's own first answer tokens (belief/ranking transfer)
    # instead of the full-vocab KL (absolute-mass transfer). "full" = v1 behavior.
    mode: str = "full"
    # Ablation-only control.  The default preserves the original gated DR path;
    # "ungated_kd" is consumed only by the T5 trainer and must be requested
    # explicitly through TBDPEN_T5_DR_CONTROL.
    control: str = "gated"
    # B3-tau: temperature on the proximity sigmoid (assign_teacher{,_ungated}).
    # Default 1.0 reproduces the original sigmoid exactly.
    temp: float = 1.0
    # Direction of the token-level KL in the full-vocab DR term.
    # "teacher_student" is D_KL(f_{u*} || f_t), the mass-covering direction the
    # objective is written with in main.tex Eq. (9)-(11), and is the method.
    # "student_teacher" is the mode-seeking reverse a reviewer asks about; it is
    # available as an ablation, not as the method, and the default must stay
    # "teacher_student" so an inherited config cannot silently flip the loss.
    kl_direction: str = "teacher_student"
    # Denominator of the DR expectation, i.e. the estimator behind E-hat_B.
    # "gated" is the self-normalized mean of the appendix ("The estimator
    # E-hat_B"): with G = {i <= B : g_{u*(x_i),t} >= tau_g}, the expectation is
    # realized as |G|^-1 sum_{i in G}, matching the base loss, which divides by
    # the realized weights sum_i w~_i rather than by B. eta_DR = 0.5 is
    # calibrated to this estimator. This is the method and the default.
    # "batch" divides by B instead, so a sample with no admissible teacher
    # enters the average as a zero. The two differ by the batch-dependent factor
    # |G|/B and are therefore not related by any fixed eta; it remains available
    # as a configuration option.
    kl_norm: str = "gated"


def kappa_from_token_logprobs(token_logp: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
    """Per-token geometric-mean teacher prob on the gold answer.

    token_logp: (B, L) log p_teacher(gold token). mask: (B, L) target-token mask.
    Returns (B,) in [0, 1] = exp(mean masked log p). Per-token (not per-sequence)
    is required: whole-sequence prob decays exponentially with length and would
    make the gate vanish for long outputs.
    """
    m = mask.to(token_logp.dtype)
    denom = m.sum(dim=1).clamp_min(1.0)
    mean_logp = (token_logp * m).sum(dim=1) / denom
    return torch.exp(mean_logp).clamp(0.0, 1.0)


def dr_kl_token(
    student_logits: "torch.Tensor",
    teacher_logits: "torch.Tensor",
    mask: "torch.Tensor",
    *,
    direction: str = "teacher_student",
) -> "torch.Tensor":
    """Per-sample token-averaged KL between the teacher and the student.

    student_logits / teacher_logits: (B, L, V) aligned to the SAME positions as
    ``mask`` (already shifted by the caller). Returns (B,).

    ``direction`` selects which argument of the KL carries the weighting mass:

      * ``"teacher_student"`` (default, and the ONLY direction the method
        claims) is KL(teacher || student) -- mass-covering: the student is
        penalised wherever the frozen sibling puts probability, so it cannot
        drop the old expert's answers on the contested boundary. This is the
        objective as written in main.tex Eq. (9)-(11);
      * ``"student_teacher"`` is KL(student || teacher) -- mode-seeking: the
        penalty is carried by the student's own mass, so it is free to ignore
        teacher modes it already assigns ~0 to. This is an ABLATION requested by
        review, not the method.

    The default branch is kept byte-for-byte identical to the pre-ablation
    expression: any restructuring here (even an algebraically equal one) would
    change the last bits of every DR run and silently break parity with the
    numbers already in the paper. Anything other than the two names above raises
    ValueError rather than falling back to the default -- a silent fallback would
    report an ablation that never ran.
    """
    if direction not in ("teacher_student", "student_teacher"):
        raise ValueError(
            "dr_kl_token direction must be 'teacher_student' or 'student_teacher', "
            f"got {direction!r}"
        )
    teacher_logp = F.log_softmax(teacher_logits.float(), dim=-1)
    student_logp = F.log_softmax(student_logits.float(), dim=-1)
    if direction == "teacher_student":
        teacher_p = teacher_logp.exp()
        kl_tok = (teacher_p * (teacher_logp - student_logp)).sum(dim=-1)  # (B, L)
    else:
        student_p = student_logp.exp()
        kl_tok = (student_p * (student_logp - teacher_logp)).sum(dim=-1)  # (B, L)
    m = mask.to(kl_tok.dtype)
    denom = m.sum(dim=1).clamp_min(1.0)
    return (kl_tok * m).sum(dim=1) / denom


# ─────────────────────────────────────────────────────────────────────────────
# Controller: precompute per-pair gates, assign per-sample teacher
# ─────────────────────────────────────────────────────────────────────────────
class DirectedReclaimController:
    """Holds the arrival-ordered gates for the current task and assigns teachers.

    Parameters
    ----------
    router : the fitted SigRoute router (needs ``route_debug``, ``_stats``, ``_graph``,
             ``_expert_ids``).
    task_order : list of task ids in arrival order (index = expert slot).
    cur_task_id : arrival index of the task currently being trained.
    cfg : DRConfig.
    """

    def __init__(
        self,
        router,
        task_order: List[str],
        cur_task_id: int,
        cfg: DRConfig,
    ) -> None:
        self.router = router
        self.task_order = [str(t) for t in task_order]
        self.cur = int(cur_task_id)
        self.cur_id = self.task_order[self.cur]
        self.cfg = cfg
        self.overlap: Dict[str, float] = {}
        self.active: Dict[str, bool] = {}
        self._expert_ids = list(getattr(router, "_expert_ids", []))
        self._prepare()

    # -- score access ---------------------------------------------------------
    def _anchor_scores(self, H: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Return final router scores R_Theta(z, u) and their task-id order."""
        dbg = self.router.route_debug(np.asarray(H, dtype=np.float32))
        return np.asarray(dbg["anchor_logits"], dtype=np.float64), list(dbg["task_id_list"])

    # -- Task-pair overlap ----------------------------------------------------
    def _g_ut(self, u_id: str) -> float:
        """Share of current-task signature mass covered by old task ``u_id``.

        g_ut = sum_m pi_{t,m} max_j w_{(u,j),(t,m)}, the quantity of the
        appendix's teacher-admissibility paragraph, with

            w_ab = exp(-D_ab),
            D_ab = coordinate-averaged Bhattacharyya distance of a and b,

        evaluated over EVERY component pair.  ``w`` is therefore a function of
        the stored marginal parameters (mu, s^2, pi) alone, which is what the
        appendix asserts and what makes A_t recomputable from a released
        checkpoint without any expert weight.

        This deliberately does NOT read ``router._graph``.  That graph keeps
        only each component's ``topology_k`` nearest neighbours plus edges below
        ``boundary_thresh``, so reading it would silently define w as zero on
        the truncated pairs -- a function of the k-NN construction, not of the
        marginals.  The two agree on every admissibility decision of the
        reported Long Sequence bank (identical per-stage counts, 35/105) but
        differ by up to 0.34 in g on individual pairs, so the paper's
        marginals-only statement is the one implemented here.
        """
        stats_t = getattr(self.router, "_stats", {}).get(self.cur_id)
        stats_u = getattr(self.router, "_stats", {}).get(u_id)
        if stats_t is None or stats_u is None:
            return 0.0
        from src.sigroute.signature.component import bhattacharyya_diag

        total = 0.0
        for comp_t in stats_t.components:
            best = max(
                (math.exp(-bhattacharyya_diag(comp_u, comp_t))
                 for comp_u in stats_u.components),
                default=0.0,
            )
            total += float(comp_t.pi) * best
        return total

    def _prepare(self) -> None:
        old_ids = self.task_order[: self.cur]
        for u_id in old_ids:
            self.overlap[u_id] = self._g_ut(u_id)
            self.active[u_id] = self.overlap[u_id] >= self.cfg.tau_g
        if self.cfg.log:
            n_act = sum(self.active.values())
            gstr = ", ".join(f"{u}:{self.overlap[u]:.3g}" for u in old_ids)
            print(
                f"[DR] task={self.cur_id} (idx {self.cur}): {n_act}/{len(old_ids)} old pairs active "
                f"| tau_g={self.cfg.tau_g:.4g} | g=[{gstr}]"
            )

    @property
    def any_active(self) -> bool:
        return any(self.active.values())

    # -- per-sample teacher assignment ----------------------------------------
    def assign_teacher(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """For a batch of current-task embeddings, return (teacher_slot, b_prox).

        Two steps, in the order the appendix specifies them. First the teacher
        is selected without reference to admissibility, u*(x) = argmax over EVERY
        u < t of the router score. Only then is its admissibility tested: the
        sample keeps its teacher if g_{u*,t} >= tau_g and is dropped (slot -1)
        otherwise. The teacher role is NOT reassigned to the best admissible
        competitor, because a task that competes less for the input is a worse
        source of supervision there.

        teacher_slot[i] is the arrival index of u*(x_i) when that teacher is
        admissible, and -1 otherwise. b_prox[i] = sigmoid(R(z_i, u*) - R(z_i, t)),
        left at 0 wherever no teacher survives.
        """
        H = np.asarray(H, dtype=np.float32)
        B = H.shape[0]
        teacher_slot = np.full(B, -1, dtype=np.int64)
        b_prox = np.zeros(B, dtype=np.float32)
        if not self.any_active:
            return teacher_slot, b_prox
        scores, cols = self._anchor_scores(H)  # (B, E)
        col_idx = {c: i for i, c in enumerate(cols)}
        if self.cur_id not in col_idx:
            return teacher_slot, b_prox
        s_t = scores[:, col_idx[self.cur_id]]
        old = [(u, self.task_order.index(u)) for u in self.task_order[: self.cur]]
        old = [(u, slot) for (u, slot) in old if u in col_idx]
        if not old:
            return teacher_slot, b_prox
        u_cols = np.array([col_idx[u] for u, _ in old])
        u_slots = np.array([slot for _, slot in old])
        u_ok = np.array([bool(self.active.get(u)) for u, _ in old])
        s_u = scores[:, u_cols]                       # (B, |old|)
        best = np.argmax(s_u, axis=1)                  # (B,) -- over ALL old tasks
        s_u_star = s_u[np.arange(B), best]
        admissible = u_ok[best]                        # (B,) -- test the winner only
        temp = max(float(self.cfg.temp), 1e-6)
        prox = (1.0 / (1.0 + np.exp(-(s_u_star - s_t) / temp))).astype(np.float32)
        teacher_slot = np.where(admissible, u_slots[best], -1).astype(np.int64)
        b_prox = np.where(admissible, prox, 0.0).astype(np.float32)
        return teacher_slot, b_prox

    def assign_teacher_random(self, H: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """Like :meth:`assign_teacher`, but each sample's teacher is drawn uniformly

        at random from the currently-ACTIVE old pool (same ``tau_g`` gate as the
        default gated path), instead of picked by max router score. ``b_prox`` is
        still the proximity sigmoid on the drawn teacher's score, for diagnostics
        and downstream gating parity with :meth:`assign_teacher`.
        """
        H = np.asarray(H, dtype=np.float32)
        B = H.shape[0]
        teacher_slot = np.full(B, -1, dtype=np.int64)
        b_prox = np.zeros(B, dtype=np.float32)
        if not self.any_active:
            return teacher_slot, b_prox
        scores, cols = self._anchor_scores(H)  # (B, E)
        col_idx = {c: i for i, c in enumerate(cols)}
        if self.cur_id not in col_idx:
            return teacher_slot, b_prox
        s_t = scores[:, col_idx[self.cur_id]]
        active_old = [(u, self.task_order.index(u)) for u in self.task_order[: self.cur] if self.active.get(u)]
        active_old = [(u, slot) for (u, slot) in active_old if u in col_idx]
        if not active_old:
            return teacher_slot, b_prox
        u_cols = np.array([col_idx[u] for u, _ in active_old])
        u_slots = np.array([slot for _, slot in active_old])
        draw = rng.integers(0, len(active_old), size=B)
        s_u_star = scores[np.arange(B), u_cols[draw]]
        teacher_slot = u_slots[draw].astype(np.int64)
        temp = max(float(self.cfg.temp), 1e-6)
        b_prox = (1.0 / (1.0 + np.exp(-(s_u_star - s_t) / temp))).astype(np.float32)
        return teacher_slot, b_prox

    def assign_teacher_ungated(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Assign the top-scoring old expert without the task-overlap gate.

        This is an ablation helper for ordinary old-teacher KD.  It deliberately
        lives beside, rather than inside, :meth:`assign_teacher` so the default
        gated path remains unchanged.  Every old task is eligible; the current
        task is used only to compute the diagnostic proximity returned alongside
        the teacher slots.
        """
        H = np.asarray(H, dtype=np.float32)
        B = H.shape[0]
        teacher_slot = np.full(B, -1, dtype=np.int64)
        b_prox = np.zeros(B, dtype=np.float32)
        if self.cur <= 0:
            return teacher_slot, b_prox
        scores, cols = self._anchor_scores(H)
        col_idx = {c: i for i, c in enumerate(cols)}
        if self.cur_id not in col_idx:
            return teacher_slot, b_prox
        old = [
            (u, slot)
            for slot, u in enumerate(self.task_order[: self.cur])
            if u in col_idx
        ]
        if not old:
            return teacher_slot, b_prox
        old_cols = np.asarray([col_idx[u] for u, _ in old])
        old_slots = np.asarray([slot for _, slot in old])
        old_scores = scores[:, old_cols]
        best = np.argmax(old_scores, axis=1)
        s_u_star = old_scores[np.arange(B), best]
        s_t = scores[:, col_idx[self.cur_id]]
        teacher_slot = old_slots[best].astype(np.int64)
        temp = max(float(self.cfg.temp), 1e-6)
        b_prox = (1.0 / (1.0 + np.exp(-(s_u_star - s_t) / temp))).astype(np.float32)
        return teacher_slot, b_prox


# ─────────────────────────────────────────────────────────────────────────────
# Loss term assembly (given student + teacher logits already aligned to `mask`)
# ─────────────────────────────────────────────────────────────────────────────
def _dr_denominator(gate: "torch.Tensor", cfg: DRConfig) -> "torch.Tensor":
    """Denominator of the DR expectation, per ``cfg.kl_norm``.

    "batch" is the minibatch size, i.e. E-hat_B of main.tex Eq. (13): the term is
    averaged over the same minibatch as the base loss, so a sample with no
    admissible teacher enters the average as a zero. "gated" divides by the
    number of open gates instead. The two differ by the factor B/|gated|, which
    is a rescaling of eta and not a different mechanism -- but that factor moves
    from batch to batch, so the two are not related by any fixed eta.

    Shared by :func:`directed_reclaim_term` and
    :func:`directed_reclaim_effective_strength` on purpose: the second exists to
    strength-match the uniform-KD control against the first, and would stop
    matching the moment the two normalizations drifted apart.
    """
    if cfg.kl_norm == "batch":
        return torch.as_tensor(
            float(gate.numel()), device=gate.device, dtype=gate.dtype
        ).clamp_min(1.0)
    if cfg.kl_norm == "gated":
        return gate.sum().clamp_min(1.0)
    raise ValueError(
        f"DRConfig.kl_norm must be 'batch' or 'gated', got {cfg.kl_norm!r}"
    )


def directed_reclaim_term(
    student_logits: "torch.Tensor",
    teacher_logits: "torch.Tensor",
    teacher_gold_logp: "torch.Tensor",
    mask: "torch.Tensor",
    gate: "torch.Tensor",
    b_prox: "torch.Tensor",
    cfg: DRConfig,
    use_c: bool = True,
    use_kappa: bool = True,
) -> "torch.Tensor":
    """Assemble the DR loss scalar.

    All logit / mask tensors are already SHIFTED and aligned (shape (B, L-1, V) /
    (B, L-1)). ``gate`` is (B,) in {0,1} (teacher assigned & gates open).
    ``teacher_gold_logp`` is (B, L-1) log p_teacher(gold). ``b_prox`` is (B,).
    ``use_c``/``use_kappa`` are ablation-only switches (default True/True
    reproduces the original formula exactly): with ``use_c=False`` the
    proximity term ``b_prox`` is replaced by ones; with ``use_kappa=False`` the
    confidence term ``kappa`` is replaced by ones AND the kappa-floor veto is
    skipped (there is no kappa signal left to veto on).

    ``cfg.kl_direction`` selects the direction of the token KL; its default
    ("teacher_student") is the published objective, so a caller that never sets
    it gets exactly the previous arithmetic.
    """
    kappa = kappa_from_token_logprobs(teacher_gold_logp, mask)       # (B,)
    if cfg.kappa_floor > 0 and use_kappa:
        gate = gate * (kappa >= cfg.kappa_floor).to(gate.dtype)
    kl = dr_kl_token(student_logits, teacher_logits, mask,
                     direction=cfg.kl_direction)                     # (B,)
    b_prox_eff = b_prox if use_c else torch.ones_like(b_prox)
    kappa_eff = kappa if use_kappa else torch.ones_like(kappa)
    per_sample = gate * b_prox_eff.to(kl.dtype) * kappa_eff * kl
    return cfg.eta * per_sample.sum() / _dr_denominator(gate, cfg)


def directed_reclaim_effective_strength(
    teacher_gold_logp: "torch.Tensor",
    mask: "torch.Tensor",
    gate: "torch.Tensor",
    b_prox: "torch.Tensor",
    cfg: DRConfig,
) -> "torch.Tensor":
    """Mean gated DR coefficient, excluding ``eta`` and token-level KL.

    The returned scalar is exactly the average multiplier used by
    :func:`directed_reclaim_term`, including the optional kappa veto.  It is
    exposed solely to strength-match the opt-in uniform-KD control; the normal
    DR loss does not call this helper.
    """
    kappa = kappa_from_token_logprobs(teacher_gold_logp, mask)
    effective_gate = gate
    if cfg.kappa_floor > 0:
        effective_gate = gate * (kappa >= cfg.kappa_floor).to(gate.dtype)
    return (
        effective_gate * b_prox.to(kappa.dtype) * kappa
    ).sum() / _dr_denominator(effective_gate, cfg)


def uniform_old_teacher_kd_term(
    student_logits: "torch.Tensor",
    teacher_logits: "torch.Tensor",
    mask: "torch.Tensor",
    strength: "torch.Tensor",
    cfg: DRConfig,
) -> "torch.Tensor":
    """Uniform old-teacher KD with a precomputed scalar DR-strength match.

    Unlike DR, this control does not place more weight on competitive examples:
    every sample receives the same detached scalar coefficient.  The caller
    chooses the top-scoring old teacher for every sample and computes
    ``strength`` from the corresponding batch under the original gated DR rule.
    """
    kl = dr_kl_token(student_logits, teacher_logits, mask)
    scalar = torch.as_tensor(strength, device=kl.device, dtype=kl.dtype).detach()
    return cfg.eta * scalar * kl.mean()


# ─────────────────────────────────────────────────────────────────────────────
# DR-v2 — restricted (renormalized) distillation at the first answer position
# ─────────────────────────────────────────────────────────────────────────────
# ``cfg.kl_direction`` is deliberately NOT threaded into the function below.
# The reviewer's direction question ("why D_KL(f_u* || f_t) and not the
# reverse?") is about the FULL-VOCAB term, where the direction decides which
# distribution's mass carries the penalty and therefore how hard the term fights
# the current-task CE for absolute probability mass.  DR-v2's KL is taken over a
# RENORMALIZED option set at a single position, so it transfers a ranking at
# ~zero mass cost and the mass-covering/mode-seeking distinction the question
# turns on does not apply.  Adding the switch here would produce an ablation row
# that answers a different question under the same name.
def directed_reclaim_term_restricted(
    student_logits: "torch.Tensor",
    teacher_logits: "torch.Tensor",
    opt_ids,
    gate: "torch.Tensor",
    b_prox: "torch.Tensor",
    cfg: DRConfig,
) -> Optional["torch.Tensor"]:
    """DR-v2: KL(teacher || student) between RENORMALIZED distributions over the
    teacher task's answer first-tokens, at the first target position only.

    Rationale (autopsy of v1): full-vocab KL demands ABSOLUTE mass on the old
    task's tokens, which conflicts with the current-task CE (mass conservation)
    — hence the kappa veto and the sharpening failure. The renormalized option
    softmax is invariant to how much absolute mass the student keeps elsewhere,
    so this term teaches the teacher's RANKING among its own answers at ~zero
    mass cost, and needs no kappa veto. At inference the same quantity is
    cashed out by restricted option scoring.

    student_logits/teacher_logits: (B, L, V), position 0 = first target token
    (T5 labels are not shifted). opt_ids: length-B list of LongTensors with the
    per-sample teacher's option first-token ids (None or <2 ids → sample skipped).
    gate/b_prox: (B,).
    """
    s0 = student_logits[:, 0, :].float()
    t0 = teacher_logits[:, 0, :].float()
    device = s0.device
    total = s0.new_zeros(())
    n = 0
    for i, ids in enumerate(opt_ids):
        if ids is None or float(gate[i]) <= 0.0:
            continue
        ids = ids.to(device)
        if ids.numel() < 2:
            continue
        p = F.log_softmax(t0[i, ids], dim=-1)
        q = F.log_softmax(s0[i, ids], dim=-1)
        kl = (p.exp() * (p - q)).sum()
        total = total + float(b_prox[i]) * kl
        n += 1
    if n == 0:
        return None
    return cfg.eta * total / n
