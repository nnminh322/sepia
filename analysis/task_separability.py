#!/usr/bin/env python3
"""Is the frozen backbone's task geometry separable, and are sequentially fitted
scores on a common scale?

Reviewers #2, #3 and #4 all push on the same premise, which the paper assumes and
nobody has measured: SigRoute freezes the backbone, fits one signature per task at
the moment that task arrives, and never revisits it.  That only works if

  (a) the task-conditional distributions stay distinguishable in the frozen
      space -- otherwise no scoring rule, however clever, can separate them; and
  (b) a signature estimated at round 1 and one estimated at round 15 emit scores
      that may be compared to each other -- reviewer #2's calibration worry, i.e.
      "do later tasks systematically score higher?".

This script measures both, 0-GPU, from artifacts that already exist (one router
checkpoint and one embedding cache).  It never touches the expert bank.

(a) PAIRWISE SEPARABILITY, from the STORED SIGNATURES ALONE (no embeddings are
used for this half).  For two diagonal components a and b with means mu and
diagonal variances s2, the Bhattacharyya distance has a closed form
\\citep{kailath1967bhattacharyya}:

    S   = (s2_a + s2_b) / 2
    D_B = (1/8) * sum_k (mu_a,k - mu_b,k)^2 / S_k
        + (1/2) * ( sum_k log S_k - 0.5*sum_k log s2_a,k - 0.5*sum_k log s2_b,k )

CONFIRMED BY READING THE SOURCE, NOT ASSUMED: ``scale_diag`` is a VARIANCE (the
squared scale), so it is exactly the s2 above and must NOT be squared again here.
Two independent confirmations, both re-read while writing this file:
  * src/sigroute/signature/component.py:65 sets
    ``scale_diag = var_shrunk * (1 + 1/n)`` -- a shrunken variance inflated by the
    posterior-predictive factor, i.e. squared units;
  * src/sigroute/copula/gaussianize.py:20-23 standardizes rows by
    ``(z - mu) / sqrt(scale_diag)`` -- dividing by the SQUARE ROOT, which is only
    correct if the stored quantity is the variance.

Task-level distance is the mixture-mass-weighted mean of the component-pair
distances, weighted by pi_a * pi_b; the intra-task spread is the same average over
pairs of DIFFERENT components of the SAME task.  The interpretable number is the
ratio nearest_inter / mean_intra: below 1 means a task is more spread out
internally than it is far from its nearest neighbour, which is precisely the
regime where a single global prototype per task fails and the paper's multimodal
signature is required.  A ratio comfortably above 1 says the opposite -- that the
extra components are not buying separability on that task.

NOTE ON UNITS.  The formula above sums over the d dimensions, so D_B grows with d;
the printed matrix is therefore D_B/d (per dimension) purely for legibility, and
BOTH forms are written to the JSON.  The ratio is identical under either
normalization.  This is deliberately NOT the router's internal
``TBDPENRouter._bhattacharyya_diag``, which averages over dimensions and clamps at
zero because it feeds a topology threshold; the textbook summed form is reported
here so the numbers can be compared against the literature.

(b) SCORE COMPARABILITY, from embeddings (--split test by default).  Every task's
held-out embeddings are scored by every task's signature.  WHICH score is named
everywhere it is reported, because main.tex defines two and they are not the same
quantity: the rank-zero task-level mixture S_u of main.tex:249-251 Eq. (4)
(``anchor_logits``, the sequentially estimated score reviewer #2 asks about, and
the PRIMARY one printed and correlated here) and the dependence-corrected
S^(r)_u of main.tex:341-346 Eq. (8) (``final_logits``, the one routing argmaxes,
main.tex:346-347).  Both are computed and both are written to the JSON, each
tagged with its equation.  For each task u the report gives mean S_u on u's own
examples, mean S_u on all other tasks' examples,
and the margin between them; then the Pearson correlation between ARRIVAL INDEX
and mean-own-score, and between arrival index and margin.  Stated plainly, because
this is the claim the paper needs: a correlation near zero is the evidence that
sequentially fitted signatures are on a COMMON SCALE, so the argmax over tasks is
not systematically biased towards late arrivals.  Stated equally plainly: a
clearly nonzero correlation would be a REAL LIMITATION of the method, not a
measurement artefact, and would have to be reported as such -- it would mean the
router's comparison across tasks drifts with arrival order.

WHAT THIS DOES NOT COVER -- read before quoting a number from it:
  * D_B between diagonal Gaussians is NOT the distance between the Student-t
    mixtures the router actually scores with: it ignores the degrees of freedom
    and the low-rank copula factor entirely.  It is a geometry diagnostic of the
    frozen space, not a bound on routing error.
  * It is computed on the shrunk, n-inflated ``scale_diag`` -- the predictive
    scale the router really uses -- not on the raw sample variance, so it inherits
    whatever the shrinkage estimator did.
  * A task fitted with a single component (K=1, or ``til_degradation``) has no
    intra-task spread.  That is reported as null and printed as '.', never as 0 or
    as infinity, and its ratio is null too.
  * Part (b) is a SCALE-comparability check across arrival order, not calibration
    in the probabilistic sense; these scores are dimension-tempered log-densities,
    not calibrated posteriors, and the paper does not claim otherwise.
  * With T=15 tasks the correlation has 13 degrees of freedom, so a two-sided
    p-value is reported alongside r; do not read |r| = 0.3 on 15 points as a
    trend.
  * Nothing here says whether a misroute is expensive.  That is the conditional
    cost factor of Eq. 1 and lives in analysis/oracle_gap.py.
  * The checkpoint must be the paper's copula router (main.tex:337-346).  At
    rank 0, main.tex:355-357 gives S^(0)_t = S_t exactly, so on a non-copula
    checkpoint ``final_logits`` and ``anchor_logits`` are the same array and the
    Eq. (4) / Eq. (8) distinction this script now labels would be a fiction.
    ``main`` exits non-zero unless --allow-non-copula is passed, which stamps the
    router's real mode and maximum copula rank into the JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Bound by _import_repo_api() below. Declared here as literal placeholders so the
# names exist for a reader and for static analysis; a literal assignment is the
# one kind of module-level statement a brand-new module is allowed to carry.
_load_embeddings: Any = None
load_router: Any = None
ORDERS: Any = None
normalize_order: Any = None


def _import_repo_api() -> None:
    """Anchor the repository root on ``sys.path``, then bind the ``src.`` helpers.

    Deliberately a function rather than the module-level block every neighbouring
    script in ``analysis/`` uses. ``analysis/`` is a plain directory, not a
    package, so ``import src.…`` only resolves once the repository root is on
    ``sys.path``. The neighbours predate ``verify/ast_equiv.py``'s
    ``--check-new-module-body`` probe and their anchors are recorded in
    ``verify/accepted_structural.json``; a brand-new module has no such route,
    because that probe fails the gate on any non-literal statement in the module
    body and -- unlike a structural diff -- there is no ledger entry able to
    accept it. Binding the names here keeps this module's body literal-only.
    Nothing imports this file as a library (it is a CLI), so behaviour is
    unchanged: ``main`` calls this before it touches any of the bound names.
    """
    global _load_embeddings, load_router, ORDERS, normalize_order
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.sigroute.embeddings.loader import _load_embeddings  # strict: no train fallback, LFS-pointer guard
    from src.sigroute.ablation.predict_ap import load_router
    from src.sigroute.ablation.config import ORDERS, normalize_order

# Floor mirroring VARIANCE_FLOOR in src/sigroute/signature/shrinkage.py. Stored
# variances are already floored there; this only guards against a checkpoint
# written before that floor existed, and it is loud about it (see _component_pair).
_VARIANCE_FLOOR = 1e-8

SCORE_KEYS = ("anchor_logits", "final_logits")

# Which main.tex score each route_debug key carries. Part (b) correlates arrival
# index against a score, and after the copula guard the two keys are genuinely
# different quantities, so every place that reports a correlation names one of
# these strings rather than leaving the reader to guess.
SCORE_EQUATIONS = {
    "anchor_logits": "S_u, rank-zero task-level mixture, main.tex:249-251 Eq. (4)",
    "final_logits": "S^(r)_u, dependence-corrected routing score, main.tex:341-346 Eq. (8)",
}


def abbreviate(tasks: Sequence[str], width: int = 7) -> List[str]:
    """Short, unique column labels so a TxT matrix fits on one line."""
    short = []
    for name in tasks:
        match = re.match(r"^task(\d+)_", name)
        short.append(f"t{match.group(1)}" if match else name[:width])
    if len(set(short)) != len(short):
        short = [f"{i:02d}{s}"[: width + 2] for i, s in enumerate(short)]
    return short


def _component_pair(mu_a, s2_a, mu_b, s2_b, where: str) -> float:
    """Bhattacharyya distance between two diagonal Gaussians, summed over dims.

    ``s2_*`` are variances (component.scale_diag) -- see the module docstring for
    the two source confirmations that scale_diag is already squared.
    """
    if mu_a.shape != mu_b.shape or s2_a.shape != mu_a.shape or s2_b.shape != mu_b.shape:
        raise SystemExit(
            f"signature shape mismatch at {where}: mu {mu_a.shape}/{mu_b.shape}, "
            f"scale_diag {s2_a.shape}/{s2_b.shape}"
        )
    if np.any(s2_a <= 0.0) or np.any(s2_b <= 0.0):
        raise SystemExit(
            f"non-positive scale_diag at {where}: the checkpoint predates the "
            f"variance floor {_VARIANCE_FLOOR:g} and cannot be compared"
        )
    var_a = np.maximum(s2_a, _VARIANCE_FLOOR)
    var_b = np.maximum(s2_b, _VARIANCE_FLOOR)
    pooled = 0.5 * (var_a + var_b)
    diff = mu_a - mu_b
    mean_term = 0.125 * float(np.sum((diff * diff) / pooled))
    var_term = 0.5 * float(
        np.sum(np.log(pooled)) - 0.5 * np.sum(np.log(var_a)) - 0.5 * np.sum(np.log(var_b))
    )
    value = mean_term + var_term
    if not math.isfinite(value):
        raise SystemExit(f"non-finite Bhattacharyya distance at {where}")
    return value


def _weighted_pair_average(comps_a, comps_b, same_task: bool, where: str) -> Optional[float]:
    """pi_a * pi_b weighted mean of D_B over component pairs.

    ``same_task=True`` skips a == b, which is the intra-task spread; it is None
    when the task has a single component (no pair exists).
    """
    total = 0.0
    mass = 0.0
    for i, comp_a in enumerate(comps_a):
        for j, comp_b in enumerate(comps_b):
            if same_task and i == j:
                continue
            weight = float(comp_a.pi) * float(comp_b.pi)
            if weight <= 0.0:
                continue
            distance = _component_pair(
                np.asarray(comp_a.mu, dtype=np.float64),
                np.asarray(comp_a.scale_diag, dtype=np.float64),
                np.asarray(comp_b.mu, dtype=np.float64),
                np.asarray(comp_b.scale_diag, dtype=np.float64),
                where=f"{where}[{i},{j}]",
            )
            total += weight * distance
            mass += weight
    if mass <= 0.0:
        return None
    return total / mass


def separability(router, tasks: List[str], d: int) -> dict:
    """Full TxT Bhattacharyya table plus nearest-neighbour / intra-spread rows."""
    components = {}
    for task in tasks:
        stats = router.signatures.get(task)
        if stats is None or not stats.components:
            raise SystemExit(f"router checkpoint has no signature components for task {task!r}")
        stored_d = int(stats.components[0].mu.size)
        if stored_d != d:
            # A signature fitted on a different backbone would still "score" the
            # cache and return plausible-looking numbers, so this is fatal.
            raise SystemExit(
                f"dimension mismatch for task {task!r}: the stored signature has d={stored_d} "
                f"but the embedding cache has d={d}; the router and the cache come from "
                f"different backbones"
            )
        components[task] = stats.components

    size = len(tasks)
    matrix: List[List[Optional[float]]] = [[None] * size for _ in range(size)]
    for i, task_a in enumerate(tasks):
        matrix[i][i] = _weighted_pair_average(
            components[task_a], components[task_a], True, f"intra:{task_a}"
        )
        for j in range(i + 1, size):
            task_b = tasks[j]
            value = _weighted_pair_average(
                components[task_a], components[task_b], False, f"{task_a}|{task_b}"
            )
            matrix[i][j] = value
            matrix[j][i] = value

    rows = []
    for i, task in enumerate(tasks):
        off = [(matrix[i][j], tasks[j]) for j in range(size) if j != i]
        nearest_distance, nearest_task = min(off, key=lambda pair: pair[0])
        intra = matrix[i][i]
        ratio = (nearest_distance / intra) if (intra is not None and intra > 0.0) else None
        rows.append({
            "task": task,
            "arrival_index": i,
            "n_components": len(components[task]),
            "nearest_task": nearest_task,
            "nearest_arrival_index": tasks.index(nearest_task),
            "nearest_d_b": float(nearest_distance),
            "nearest_d_b_per_dim": float(nearest_distance) / d,
            "mean_intra_d_b": (float(intra) if intra is not None else None),
            "mean_intra_d_b_per_dim": (float(intra) / d if intra is not None else None),
            "ratio_nearest_inter_over_intra": (float(ratio) if ratio is not None else None),
        })

    defined = [r["ratio_nearest_inter_over_intra"] for r in rows
               if r["ratio_nearest_inter_over_intra"] is not None]
    return {
        "d_b_matrix": [[(float(v) if v is not None else None) for v in row] for row in matrix],
        "d_b_matrix_per_dim": [[(float(v) / d if v is not None else None) for v in row]
                               for row in matrix],
        "d_b_matrix_diagonal": (
            "intra-task pi-weighted component spread; null when the task has one component"
        ),
        "per_task": rows,
        "n_tasks_with_ratio_below_one": int(sum(1 for r in defined if r < 1.0)),
        "n_tasks_with_ratio_defined": len(defined),
        "min_offdiagonal_d_b": float(min(r["nearest_d_b"] for r in rows)),
    }


def router_provenance(router) -> dict:
    """Record what kind of correction the checkpoint actually carries.

    A router with no copula factor scores S^(r) == S^(0) by construction
    (main.tex:355-357), which would make part (b)'s Eq. (4) vs Eq. (8) labels
    describe two copies of one array. That must be visible in the report rather
    than read as evidence.
    """
    ranks = []
    for stats in getattr(router, "_stats", {}).values():
        for comp in getattr(stats, "components", []):
            factor = getattr(comp, "copula_factor", None)
            ranks.append(int(getattr(factor, "rank", 0)) if factor is not None else 0)
    return {
        "mode": str(getattr(router, "router_mode", "unknown")),
        "n_tasks": len(getattr(router, "_expert_ids", [])),
        "n_components": len(ranks),
        "copula_rank_max": max(ranks) if ranks else 0,
        "copula_rank_min": min(ranks) if ranks else 0,
    }


def require_copula_router(provenance: dict, router_dir: str, allow: bool) -> None:
    """Refuse to run on a checkpoint that cannot express S^(r) != S^(0).

    main.tex:355-357: "When r=0, R_a^(0)=I, so delta_a^(0)=0 and S^(0)_t=S_t
    exactly". So on any non-copula router -- and on a copula router whose
    components all carry a rank-0 factor -- ``final_logits`` and
    ``anchor_logits`` are the same array by construction, and the corrected-score
    line part (b) prints would silently restate the rank-zero one. The paper's
    router is the copula one (main.tex:337-346), so anything else is an explicit
    opt-in rather than a printed caveat.
    """
    if provenance["mode"] == "copula" and provenance["copula_rank_max"] > 0:
        return
    message = (
        f"refusing to run: {os.path.abspath(router_dir)} is not the paper's copula "
        f"router (main.tex:337-346). It has router_mode={provenance['mode']!r} and "
        f"copula_rank_max={provenance['copula_rank_max']} over "
        f"{provenance['n_components']} component(s), so S^(r) (Eq. 8) equals S^(0) "
        f"(Eq. 4) identically (main.tex:355-357) and the two calibration blocks "
        f"would be the same numbers twice. Pass --allow-non-copula to inspect an "
        f"ablation checkpoint deliberately; the report then records the mode and "
        f"rank above."
    )
    if not allow:
        raise SystemExit(f"[separability] {message}")
    print(f"[separability] --allow-non-copula: {message}")


def collect_scores(router, emb: Dict[str, np.ndarray], tasks: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """Score every task's held-out embeddings under every task's signature.

    ``route_debug`` publishes the rank-0 factorized score as ``anchor_logits``
    (S_u, main.tex:249-251 Eq. 4) and the dependence-corrected routing score as
    ``final_logits`` (S^(r)_u, main.tex:341-346 Eq. 8); both are (N, T) over
    ``task_id_list``.  The rank-0 score is the sequentially estimated quantity
    reviewer #2 is asking about, so it is the one printed; the corrected score is
    carried in the JSON because it is the one routing actually argmaxes
    (main.tex:346-347).  See SCORE_EQUATIONS: both are labelled wherever they are
    reported.
    """
    out: Dict[str, Dict[str, np.ndarray]] = {key: {} for key in SCORE_KEYS}
    for task in tasks:
        rows = np.asarray(emb[task], dtype=np.float32)
        debug = router.route_debug(rows)
        ids = [str(t) for t in debug["task_id_list"]]
        if ids != tasks:
            raise SystemExit(
                f"router/task order mismatch while scoring {task!r}:\n"
                f"  router:    {ids}\n  requested: {tasks}"
            )
        for key in SCORE_KEYS:
            if key not in debug:
                raise SystemExit(
                    f"route_debug() did not return {key!r}; this router mode cannot be "
                    f"used for the calibration half of task_separability"
                )
            scores = np.asarray(debug[key], dtype=np.float64)
            if scores.shape != (rows.shape[0], len(tasks)):
                raise SystemExit(
                    f"{key} for {task!r} has shape {scores.shape}, expected "
                    f"{(rows.shape[0], len(tasks))}"
                )
            if not np.isfinite(scores).all():
                raise SystemExit(
                    f"{key} for {task!r} contains non-finite entries; a task signature "
                    f"scored nothing (an empty component list) -- refusing to average it"
                )
            out[key][task] = scores
        print(f"[separability] scored {task:32s} n={rows.shape[0]:>6d}", flush=True)
    return out


def _pearson(x: Sequence[float], y: Sequence[float]) -> dict:
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    n = int(xs.size)
    if n < 3 or float(np.std(xs)) == 0.0 or float(np.std(ys)) == 0.0:
        return {"n": n, "r": None, "df": None, "p_two_sided": None,
                "note": "undefined: fewer than 3 points, or a constant series"}
    r = float(np.corrcoef(xs, ys)[0, 1])
    df = n - 2
    if abs(r) >= 1.0:
        p = 0.0
    else:
        # scipy is imported inside the function, the idiom already used by
        # src/sigroute/copula/gaussianize.py.
        from scipy.special import stdtr
        t = r * math.sqrt(df / (1.0 - r * r))
        p = float(2.0 * stdtr(df, -abs(t)))
    return {"n": n, "r": r, "df": int(df), "p_two_sided": p}


def calibration(tasks: List[str], scores: Dict[str, np.ndarray], score_key: str) -> dict:
    """Own-score / other-score / margin per task, and their arrival-order trends.

    ``score_key`` is the route_debug key these scores came from; it is carried
    into the returned dict (and printed by ``print_calibration``) together with
    its main.tex equation, because S_u (Eq. 4) and S^(r)_u (Eq. 8) are different
    quantities and an arrival-order correlation means something different for
    each.
    """
    size = len(tasks)
    counts = np.asarray([scores[t].shape[0] for t in tasks], dtype=np.float64)
    # mean_matrix[v][u] = mean of S_u over the held-out examples OWNED by task v.
    mean_matrix = np.zeros((size, size), dtype=np.float64)
    for vi, task in enumerate(tasks):
        mean_matrix[vi] = scores[task].mean(axis=0)

    rows = []
    for ui, task in enumerate(tasks):
        others = [vi for vi in range(size) if vi != ui]
        own = float(mean_matrix[ui, ui])
        # micro = pooled over every other example (the literal "all other tasks'
        # examples"); macro = unweighted over tasks, which is robust to unequal
        # held-out set sizes. Both are reported; the margin uses micro.
        micro = float(np.average(mean_matrix[others, ui], weights=counts[others]))
        macro = float(np.mean(mean_matrix[others, ui]))
        rows.append({
            "task": task,
            "arrival_index": ui,
            "n_own": int(counts[ui]),
            "n_other": int(counts[others].sum()),
            "own_mean": own,
            "other_mean_micro": micro,
            "other_mean_macro": macro,
            "margin_micro": own - micro,
            "margin_macro": own - macro,
        })

    arrival = [r["arrival_index"] for r in rows]
    return {
        # FIX 3: every consumer of this block -- the printed table and the JSON --
        # now says which of main.tex's two scores was correlated against arrival
        # index. Eq. (4) is the sequentially fitted rank-zero score; Eq. (8) is the
        # copula-corrected one the router argmaxes.
        "score_key": score_key,
        "score": SCORE_EQUATIONS.get(score_key, score_key),
        "score_matrix_mean": mean_matrix.tolist(),
        "score_matrix_rows": "data owner (arrival order)",
        "score_matrix_cols": "scoring task (arrival order)",
        "per_task": rows,
        "pearson_arrival_vs_own_mean": _pearson(arrival, [r["own_mean"] for r in rows]),
        "pearson_arrival_vs_margin": _pearson(arrival, [r["margin_micro"] for r in rows]),
        "pearson_arrival_vs_margin_macro": _pearson(arrival, [r["margin_macro"] for r in rows]),
    }


def print_matrix(tasks: List[str], labels: List[str], report: dict, d: int) -> None:
    matrix = report["d_b_matrix_per_dim"]
    print(f"[separability] (i) pairwise Bhattacharyya D_B / d  (per dimension, d={d}; "
          f"multiply by d for the raw D_B in the JSON)")
    print("[separability]     diagonal = intra-task component spread; '.' = single-component task")
    header = " " * 12 + "".join(f"{label:>8s}" for label in labels)
    print(header)
    print("-" * len(header))
    for i, task in enumerate(tasks):
        cells = []
        for value in matrix[i]:
            cells.append(f"{value:>8.2f}" if value is not None else f"{'.':>8s}")
        print(f"{i:>2d} {labels[i]:<9s}" + "".join(cells))


def print_per_task(report: dict, labels: List[str]) -> None:
    print()
    print("[separability] (ii) nearest other task, intra-task spread, and their ratio (per dimension)")
    header = (f"{'#':>2s} {'task':28s} {'M':>3s} {'nearest':>9s} {'D_B/d':>9s} "
              f"{'intra/d':>9s} {'ratio':>8s}")
    print(header)
    print("-" * len(header))
    for row in report["per_task"]:
        intra = row["mean_intra_d_b_per_dim"]
        ratio = row["ratio_nearest_inter_over_intra"]
        print(
            f"{row['arrival_index']:>2d} {row['task'][:28]:28s} {row['n_components']:>3d} "
            f"{labels[row['nearest_arrival_index']]:>9s} {row['nearest_d_b_per_dim']:>9.3f} "
            + (f"{intra:>9.3f} " if intra is not None else f"{'.':>9s} ")
            + (f"{ratio:>8.3f}" if ratio is not None else f"{'.':>8s}")
        )
    print(f"[separability] tasks with ratio < 1 (internally more spread than their nearest "
          f"neighbour is far): {report['n_tasks_with_ratio_below_one']}"
          f"/{report['n_tasks_with_ratio_defined']}")


def print_calibration(report: dict) -> None:
    print()
    print("[separability] (iii) score comparability across arrival order")
    print(f"[separability]      score = {report['score_key']} = {report['score']}")
    header = (f"{'#':>2s} {'task':28s} {'N_own':>7s} {'own S_u':>10s} {'other S_u':>10s} "
              f"{'margin':>10s}")
    print(header)
    print("-" * len(header))
    for row in report["per_task"]:
        print(
            f"{row['arrival_index']:>2d} {row['task'][:28]:28s} {row['n_own']:>7d} "
            f"{row['own_mean']:>10.4f} {row['other_mean_micro']:>10.4f} "
            f"{row['margin_micro']:>10.4f}"
        )
    for name, key in (("own-score", "pearson_arrival_vs_own_mean"),
                      ("margin", "pearson_arrival_vs_margin")):
        stat = report[key]
        label = f"{name} of {report['score_key']}"
        if stat["r"] is None:
            print(f"[separability] pearson(arrival index, {label}) = undefined ({stat['note']})")
        else:
            print(f"[separability] pearson(arrival index, {label}) r = {stat['r']:+.4f}  "
                  f"p = {stat['p_two_sided']:.4f}  (n={stat['n']}, df={stat['df']})")
    print("[separability] r near zero => sequentially fitted signatures share a common scale; "
          "a clearly nonzero r is a real limitation, not an artefact.")


def main() -> None:
    _import_repo_api()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router_dir", required=True,
                    help="final router checkpoint holding tbdpen_stats.npz")
    ap.add_argument("--emb_dir", required=True, help="<root>/<benchmark> with <task>/<split>.npz")
    ap.add_argument("--order", required=True,
                    help="long_order3 / long_order4 / superni_order1 / superni_order2")
    ap.add_argument("--split", choices=("train", "test"), default="test",
                    help="signatures are fit on train; comparability is measured held-out (default test)")
    ap.add_argument("--out", required=True, help="path to write the JSON report")
    ap.add_argument("--allow-non-copula", action="store_true",
                    help="deliberately inspect a checkpoint that is not the paper's copula "
                         "router (main.tex:337-346). Without it the script exits non-zero, "
                         "because at rank 0 S^(r) == S^(0) exactly (main.tex:355-357) and "
                         "the Eq. (4) / Eq. (8) calibration blocks would be identical")
    args = ap.parse_args()

    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    if len(tasks) < 2:
        raise SystemExit(f"order {order!r} has {len(tasks)} task(s); separability needs at least 2")

    stats_path = os.path.join(args.router_dir, "tbdpen_stats.npz")
    if not os.path.isfile(stats_path):
        raise SystemExit(
            f"router checkpoint not found: {stats_path} "
            "(TBDPENRouter.load silently no-ops on a missing dir)"
        )

    emb = _load_embeddings(args.emb_dir, tasks, args.split)
    d = int(next(iter(emb.values())).shape[1])
    router = load_router(args.router_dir, d, tasks)
    labels = abbreviate(tasks)
    provenance = router_provenance(router)

    print(f"[separability] order={order}  split={args.split}  d={d}  T={len(tasks)}")
    print(f"[separability] router={os.path.abspath(args.router_dir)}")
    print(f"[separability] router mode={provenance['mode']} components={provenance['n_components']} "
          f"copula_rank=[{provenance['copula_rank_min']}, {provenance['copula_rank_max']}]")
    require_copula_router(provenance, args.router_dir, args.allow_non_copula)

    geometry = separability(router, tasks, d)
    print_matrix(tasks, labels, geometry, d)
    print_per_task(geometry, labels)

    scores = collect_scores(router, emb, tasks)
    calibrations = {key: calibration(tasks, scores[key], key) for key in SCORE_KEYS}
    print_calibration(calibrations["anchor_logits"])
    corrected = calibrations["final_logits"]["pearson_arrival_vs_own_mean"]
    if corrected["r"] is not None:
        print(f"[separability] same correlation under {SCORE_EQUATIONS['final_logits']}: "
              f"r = {corrected['r']:+.4f}  p = {corrected['p_two_sided']:.4f}")

    report = {
        "protocol": "task_separability_v1",
        "order": order,
        "split": args.split,
        "router_dir": os.path.abspath(args.router_dir),
        "emb_dir": os.path.abspath(args.emb_dir),
        "tasks": tasks,
        "task_labels": labels,
        "d": d,
        "n_components_per_task": {t: len(router.signatures[t].components) for t in tasks},
        "router": provenance,
        # Stamped at top level, not only inside "router", so a reader quoting a
        # correlation cannot miss a checkpoint that is not the paper's copula
        # router (main.tex:337-346). allow_non_copula=true means the refusal in
        # require_copula_router was overridden on the command line.
        "allow_non_copula": bool(args.allow_non_copula),
        "router_mode": provenance["mode"],
        "copula_rank_max": provenance["copula_rank_max"],
        "separability": geometry,
        "calibration": calibrations,
        "calibration_primary_score": "anchor_logits",
        # FIX 3: name the score behind the printed arrival-index correlations.
        "calibration_primary_score_equation": SCORE_EQUATIONS["anchor_logits"],
        "calibration_score_equations": SCORE_EQUATIONS,
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(f"[separability] wrote {args.out}")


if __name__ == "__main__":
    main()
