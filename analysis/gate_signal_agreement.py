#!/usr/bin/env python3
"""Do the rank-0 training signals agree with the rank-r routing signals?

Answers the reviewer objection "the training objective uses rank-zero scores
exclusively, while routing uses rank-r corrected scores; would using corrected
scores for the training weighting change results?" without retraining anything.

main.tex ("Competition-Aware Training of the New Expert") states that "all
geometric signals use the fixed rank-zero scores S_u, keeping training
independent of the dependence rank r". That is a design claim about a knob that
was never turned, so the honest question is how much the knob would move if it
were. Two quantities decide it, both computable from stored artifacts:

  * the teacher choice  u*(x) = argmax_{u<t} S_u(z)  (main.tex:393-399, the
    unnumbered display just above Eq. 10), and
  * the competition gate c_{tu*}(x) = sigmoid(S_{u*}(z) - S_t(z))
    (main.tex:406-413, Eq. 10),

each evaluated twice -- once under the rank-0 score S^(0) = S_t of Eq. (4)
(main.tex:249-251, the task-level Student-t mixture) that training actually
used, once under the rank-r corrected score S^(r) of Eq. (8) (main.tex:341-346)
that routing uses. If the two agree, the rank-0 choice is free (and cheaper),
not a compromise.

THE CHECKPOINT MUST BE THE PAPER'S COPULA ROUTER
------------------------------------------------
main.tex:337-346 makes S^(r) differ from S_t only through the copula correction
delta_a^(r) of Eq. (7), and main.tex:355-357 states the nesting explicitly: "When
r=0, R_a^(0)=I, so delta_a^(0)=0 and S^(0)_t=S_t exactly". A checkpoint that is
not in copula mode -- or one in copula mode whose components all carry rank-0
factors -- therefore returns final_logits == anchor_logits by construction, and
this script would print a perfect-agreement table that measures nothing. That is
a refusal, not a warning: ``main`` exits non-zero unless --allow-non-copula is
passed, and that escape hatch stamps the router's real mode and maximum copula
rank into the JSON so the vacuity travels with the number.

WHY THE FINAL ROUTER CHECKPOINT IS SUFFICIENT
---------------------------------------------
The stage-t controller only ever saw columns {u : u <= t}, while --router_dir
points at the finished run's router, which holds all T. Restricting the final
router's score matrices to those columns reproduces the stage-t matrices
EXACTLY, because in ``TBDPENRouter._copula_scores`` every column is a function
of that task's own frozen signature alone: the loop runs per expert id over
``self._stats[eid].components``, and each component's ``copula_factor`` was fit
once, from that component's own training rows, at arrival (router.py:193-195).
No column is refit when a later task arrives, so no column drifts. This script
therefore needs one checkpoint, not T of them.

WHAT THE GATE-RESTRICTED COLUMN IS FOR (the point of this script)
-----------------------------------------------------------------
A raw teacher-disagreement rate overstates the effect, and quoting it alone
would be misleading. The teacher only enters the loss multiplied by c_{tu*}, so
a row where u*_0 != u*_r but c_0 ~ 0 contributes ~nothing to the gradient
either way: the two rank choices pick different teachers for an example that is
not being taught. Only rows whose gate carries weight can change training.
The table therefore reports BOTH the unconditional disagreement and the
disagreement restricted to rows with c_0 > 0.5, i.e. rows where the old
signature already outscores the current one. Read the second column as the
answer to the reviewer; read the first as its (loose) upper bound.

WHAT IS NOT COVERED
-------------------
  * This measures the INPUT-side signals only. It does not retrain an expert, so
    it bounds the perturbation to the objective, it does not measure the change
    in the trained weights or in AP. A near-zero perturbation makes a large
    downstream change implausible; it does not prove it impossible.
  * kappa_{tu*}, the output-side gate, is not touched: it is a teacher forward
    over gold answers and needs a GPU (see analysis/dr_gate_dist.py). Rank r
    affects kappa only through the choice of u*, which is exactly what the
    teacher-disagreement column measures.
  * u* is taken over ALL old tasks u < t, matching main.tex:393-399
    (u*(x) = argmax_{u<t} S_u(z), an unrestricted argmax) and the DRConfig
    default tau_g = 0.0. The implementation-only admissibility set
    A_t = {u : g_ut >= tau_g} is NOT applied; a tau_g > 0 ablation restricts the
    argmax to a subset and could give a different disagreement rate.
  * The geometry-aware base loss reuses the same rank-0 margins through a
    different squashing, so these numbers are indicative for the base weight
    w~_i but are not a re-derivation of it.
  * Default --split train because the gates are computed on TRAINING examples of
    the arriving task, not on test. Passing --split test answers a different
    (deployment-side) question and should be labelled as such.

0-GPU: loads one router checkpoint and cached embeddings, and calls
``router.route_debug``, which returns both score matrices in a single pass.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, List, Optional, Tuple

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

# Score rows in blocks, as analysis/dr_verdict.py does. The copula PIT step
# materializes an (n_block, d) float64 temporary per component, so scoring a
# whole train split in one call is a memory hazard on a laptop. Blocking is
# exact here: every row of both score matrices depends on that row alone.
_BLOCK = 2048


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-free logistic. The score gap is a log-density difference and can
    reach several hundred, where a naive 1/(1+exp(-x)) warns and returns nan."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_neg = np.exp(x[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Pearson r, or None when it is undefined (fewer than 2 rows, or a constant
    column). None is returned rather than nan so the JSON says "undefined"
    instead of shipping a nan that a downstream reader may coerce to 0."""
    if a.size < 2:
        return None
    a = np.asarray(a, dtype=np.float64) - float(np.mean(a))
    b = np.asarray(b, dtype=np.float64) - float(np.mean(b))
    na = float(np.sqrt(np.dot(a, a)))
    nb = float(np.sqrt(np.dot(b, b)))
    if na <= 0.0 or nb <= 0.0:
        return None
    return float(np.dot(a, b) / (na * nb))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (the standard Spearman convention), vectorized."""
    _, inverse, counts = np.unique(np.asarray(x, dtype=np.float64),
                                   return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)                       # last 1-based rank of each tie group
    means = ends - (counts - 1) / 2.0              # mean of ends-counts+1 .. ends
    return means[inverse]


def _spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Spearman rho as Pearson on average ranks.

    Deliberately scipy-free even though scipy is already a hard dependency of
    the copula scorer this script calls (src/sigroute/copula/gaussianize.py
    imports it inside the function). The reason is not portability, it is that
    routing this through _pearson makes rho and r share one definition of
    "undefined": a saturated gate (every c = 1.0 for a task) is a real case
    here, and scipy.stats.spearmanr would emit a nan plus a warning while
    _pearson returns None. One code path, one degenerate-case policy.
    """
    if a.size < 2:
        return None
    return _pearson(_average_ranks(a), _average_ranks(b))


def score_matrices(router, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return (rank0, corrected, task_id_list) for every row of H.

    ``route_debug`` emits ``anchor_logits`` = the rank-0 statistical score S_u
    that training uses, and ``final_logits`` = the rank-r corrected score S^(r)
    that routing uses, in one pass over the same rows.
    """
    H = np.asarray(H, dtype=np.float32)
    if H.ndim == 1:
        H = H.reshape(1, -1)
    rank0_parts: List[np.ndarray] = []
    corrected_parts: List[np.ndarray] = []
    cols: Optional[List[str]] = None
    for start in range(0, H.shape[0], _BLOCK):
        debug = router.route_debug(H[start:start + _BLOCK])
        block_cols = [str(c) for c in debug["task_id_list"]]
        if cols is None:
            cols = block_cols
        elif block_cols != cols:
            raise SystemExit(
                "router.route_debug changed its task_id_list between blocks: "
                f"{cols} -> {block_cols}. Refusing to join score columns by index."
            )
        rank0_parts.append(np.asarray(debug["anchor_logits"], dtype=np.float64))
        corrected_parts.append(np.asarray(debug["final_logits"], dtype=np.float64))
    rank0 = np.concatenate(rank0_parts, axis=0)
    corrected = np.concatenate(corrected_parts, axis=0)
    assert cols is not None
    if rank0.shape != corrected.shape or rank0.shape != (H.shape[0], len(cols)):
        raise SystemExit(
            f"route_debug returned mismatched score shapes: anchor {rank0.shape}, "
            f"final {corrected.shape}, expected {(H.shape[0], len(cols))}"
        )
    return rank0, corrected, cols


def analyze_task(router, H: np.ndarray, tasks: List[str], arrival: int) -> dict:
    """Teacher/gate agreement between S^(0) and S^(r) for one arriving task.

    Columns are restricted to the old tasks u < arrival plus the arriving task
    itself, which is exactly the column set the stage-``arrival`` controller had
    (see the module docstring for why the final checkpoint reproduces it).
    """
    task = tasks[arrival]
    rank0, corrected, cols = score_matrices(router, H)
    col_of = {c: j for j, c in enumerate(cols)}
    needed = tasks[:arrival + 1]
    missing = [t for t in needed if t not in col_of]
    if missing:
        raise SystemExit(
            f"router checkpoint has no score column for {missing} "
            f"(needed to reconstruct stage {arrival} of task {task}); "
            f"router columns are {cols}"
        )

    old_cols = np.array([col_of[u] for u in tasks[:arrival]], dtype=np.int64)
    t_col = col_of[task]
    n = int(rank0.shape[0])
    rows = np.arange(n)

    s0_old = rank0[:, old_cols]
    sr_old = corrected[:, old_cols]
    u_star_0 = s0_old.argmax(axis=1)
    u_star_r = sr_old.argmax(axis=1)

    # main.tex:406-413 Eq. (10): c_{tu*}(x) = sigm(S_{u*}(z) - S_t(z)), with u*
    # the unrestricted argmax_{u<t} S_u(z) of main.tex:393-399 taken over
    # old_cols = ALL of tasks[:arrival] above (no tau_g admissibility set, no
    # top-k), and S the task-level mixture score of main.tex:249-251 Eq. (4),
    # which route_debug publishes as anchor_logits. Evaluated under each score
    # with ITS OWN argmax teacher -- the counterfactual is "train the whole
    # signal on S^(r)", not "keep the rank-0 teacher and rescore it".
    c0 = _sigmoid(s0_old[rows, u_star_0] - rank0[:, t_col])
    cr = _sigmoid(sr_old[rows, u_star_r] - corrected[:, t_col])
    abs_dc = np.abs(c0 - cr)

    disagree = u_star_0 != u_star_r
    gate = c0 > 0.5                       # rows where the regularizer has weight
    n_gate = int(gate.sum())
    n_dis_gate = int(np.count_nonzero(disagree & gate))

    return {
        "task": task,
        "arrival_index": arrival,
        "n": n,
        "n_old_tasks": int(old_cols.size),
        "n_disagree": int(np.count_nonzero(disagree)),
        "disagree_pct": 100.0 * float(np.count_nonzero(disagree)) / n if n else 0.0,
        "n_gate": n_gate,
        "gate_pct": 100.0 * n_gate / n if n else 0.0,
        "n_disagree_gate": n_dis_gate,
        "disagree_pct_gate": (100.0 * n_dis_gate / n_gate) if n_gate else None,
        "mean_c0": float(c0.mean()) if n else None,
        "mean_cr": float(cr.mean()) if n else None,
        "mean_abs_dc": float(abs_dc.mean()) if n else None,
        "max_abs_dc": float(abs_dc.max()) if n else None,
        "mean_abs_dc_gate": float(abs_dc[gate].mean()) if n_gate else None,
        "pearson": _pearson(c0, cr),
        "spearman": _spearman(c0, cr),
        "_c0": c0,
        "_cr": cr,
    }


def router_provenance(router) -> dict:
    """Record what kind of correction the checkpoint actually carries.

    A router with no copula factor scores S^(r) == S^(0) by construction, which
    would report perfect agreement for a vacuous reason. That must be visible in
    the report rather than read as evidence.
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
    components all carry a rank-0 factor -- final_logits and anchor_logits are
    the same array by construction and every agreement statistic below is
    vacuous. Previously this was only a printed WARNING after the table, which a
    reader can miss; the paper's router is the copula one (main.tex:337-346), so
    anything else is now an explicit opt-in.
    """
    if provenance["mode"] == "copula" and provenance["copula_rank_max"] > 0:
        return
    message = (
        f"refusing to run: {os.path.abspath(router_dir)} is not the paper's copula "
        f"router (main.tex:337-346). It has router_mode={provenance['mode']!r} and "
        f"copula_rank_max={provenance['copula_rank_max']} over "
        f"{provenance['n_components']} component(s), so S^(r) (Eq. 8) equals S^(0) "
        f"(Eq. 4) identically (main.tex:355-357) and every agreement number would "
        f"be vacuous. Pass --allow-non-copula to inspect an ablation checkpoint "
        f"deliberately; the report then records the mode and rank above."
    )
    if not allow:
        raise SystemExit(f"[gate] {message}")
    print(f"[gate] --allow-non-copula: {message}")


def _fmt(value: Optional[float], width: int, digits: int) -> str:
    """None prints as n/a, never as 0 or nan: an undefined correlation and a zero
    correlation are opposite readings of the same table cell."""
    if value is None:
        return f"{'n/a':>{width}s}"
    return f"{value:>{width}.{digits}f}"


def _fmt_pct(value: Optional[float], width: int) -> str:
    if value is None:
        return f"{'n/a':>{width}s}"
    return f"{value:>{width - 1}.3f}%"


def main() -> None:
    _import_repo_api()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router_dir", required=True,
                    help="final router checkpoint holding tbdpen_stats.npz")
    ap.add_argument("--emb_dir", required=True, help="<root>/<benchmark> with <task>/<split>.npz")
    ap.add_argument("--order", required=True,
                    help="long_order3 / long_order4 / superni_order1 / superni_order2")
    ap.add_argument("--split", choices=("train", "test"), default="train",
                    help="train (default) is the protocol split: the DR teacher and the "
                         "competition gate are computed on the arriving task's TRAINING "
                         "examples; test answers a different, deployment-side question")
    ap.add_argument("--out", required=True, help="path to write the JSON report")
    ap.add_argument("--allow-non-copula", action="store_true",
                    help="deliberately inspect a checkpoint that is not the paper's copula "
                         "router (main.tex:337-346). Without it the script exits non-zero, "
                         "because at rank 0 S^(r) == S^(0) exactly (main.tex:355-357) and "
                         "the agreement table would be vacuous")
    args = ap.parse_args()

    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    if not os.path.isdir(args.router_dir):
        raise SystemExit(f"router_dir does not exist: {os.path.abspath(args.router_dir)}")
    if not os.path.isdir(args.emb_dir):
        raise SystemExit(f"emb_dir does not exist: {os.path.abspath(args.emb_dir)}")

    emb = _load_embeddings(args.emb_dir, tasks, args.split)
    d = next(iter(emb.values())).shape[1]
    # load_router raises SystemExit on a missing tbdpen_stats.npz (TBDPENRouter.load
    # silently no-ops there) and on a signature/order mismatch.
    router = load_router(args.router_dir, d, tasks)
    provenance = router_provenance(router)

    print(f"[gate] order={order}  split={args.split}  router={os.path.abspath(args.router_dir)}")
    print(f"[gate] router mode={provenance['mode']} tasks={provenance['n_tasks']} "
          f"components={provenance['n_components']} "
          f"copula_rank=[{provenance['copula_rank_min']}, {provenance['copula_rank_max']}]")
    require_copula_router(provenance, args.router_dir, args.allow_non_copula)

    rows: List[dict] = []
    skipped: List[dict] = []
    for arrival, task in enumerate(tasks):
        if arrival == 0:
            skipped.append({"task": task, "arrival_index": 0,
                            "reason": "no old competitor: u* is undefined at the first arrival"})
            print(f"[gate] skipping {task}: arrival index 0 has no old task to compete with")
            continue
        rows.append(analyze_task(router, emb[task], tasks, arrival))

    if not rows:
        raise SystemExit(f"order {order} has {len(tasks)} task(s); need at least 2 to form a teacher")

    all_c0 = np.concatenate([r["_c0"] for r in rows])
    all_cr = np.concatenate([r["_cr"] for r in rows])
    all_abs = np.abs(all_c0 - all_cr)
    total_n = int(all_c0.size)
    total_dis = sum(r["n_disagree"] for r in rows)
    total_gate = sum(r["n_gate"] for r in rows)
    total_dis_gate = sum(r["n_disagree_gate"] for r in rows)
    gate_mask = all_c0 > 0.5

    total = {
        "n": total_n,
        "n_tasks_scored": len(rows),
        "n_disagree": total_dis,
        "disagree_pct": 100.0 * total_dis / total_n if total_n else 0.0,
        "n_gate": total_gate,
        "gate_pct": 100.0 * total_gate / total_n if total_n else 0.0,
        "n_disagree_gate": total_dis_gate,
        "disagree_pct_gate": (100.0 * total_dis_gate / total_gate) if total_gate else None,
        "mean_c0": float(all_c0.mean()),
        "mean_cr": float(all_cr.mean()),
        "mean_abs_dc": float(all_abs.mean()),
        "max_abs_dc": float(all_abs.max()),
        "mean_abs_dc_gate": float(all_abs[gate_mask].mean()) if total_gate else None,
        # Pooled over every scored row rather than averaged over per-task
        # coefficients: a mean of correlations is not a correlation.
        "pearson": _pearson(all_c0, all_cr),
        "spearman": _spearman(all_c0, all_cr),
    }

    header = (f"{'task':34s} {'n':>7s} {'dis%':>7s} {'dis%|c0>.5':>11s} "
              f"{'mean c0':>8s} {'mean cr':>8s} {'mean|dc|':>9s} {'pearson':>8s} {'spearman':>9s}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['task'][:34]:34s} {row['n']:>7d} {_fmt_pct(row['disagree_pct'], 7)} "
            f"{_fmt_pct(row['disagree_pct_gate'], 11)} "
            f"{_fmt(row['mean_c0'], 8, 4)} {_fmt(row['mean_cr'], 8, 4)} "
            f"{_fmt(row['mean_abs_dc'], 9, 5)} {_fmt(row['pearson'], 8, 4)} "
            f"{_fmt(row['spearman'], 9, 4)}"
        )
    print("-" * len(header))
    print(
        f"{'TOTAL':34s} {total['n']:>7d} {_fmt_pct(total['disagree_pct'], 7)} "
        f"{_fmt_pct(total['disagree_pct_gate'], 11)} "
        f"{_fmt(total['mean_c0'], 8, 4)} {_fmt(total['mean_cr'], 8, 4)} "
        f"{_fmt(total['mean_abs_dc'], 9, 5)} {_fmt(total['pearson'], 8, 4)} "
        f"{_fmt(total['spearman'], 9, 4)}"
    )
    print(f"[gate] dis% is over ALL rows; dis%|c0>.5 is over the {total['n_gate']} rows "
          f"({total['gate_pct']:.2f}% of {total['n']}) whose competition gate carries weight -- "
          "a teacher flip on a closed gate changes no gradient, so the second column is the "
          "one that answers the question")

    if total["max_abs_dc"] == 0.0 and total_dis == 0:
        print("[gate] WARNING: S^(r) is identical to S^(0) on every scored row. This "
              "checkpoint carries no active rank-r correction "
              f"(mode={provenance['mode']}, copula_rank_max={provenance['copula_rank_max']}), "
              "so the perfect agreement above is vacuous and must NOT be quoted as evidence.")

    report = {
        "protocol": "gate_signal_agreement_v1",
        "order": order,
        "router_dir": os.path.abspath(args.router_dir),
        "emb_dir": os.path.abspath(args.emb_dir),
        "split": args.split,
        "tasks": tasks,
        "router": provenance,
        # Stamped at top level, not only inside "router", so a reader who quotes
        # the totals cannot miss that the checkpoint was not the paper's copula
        # router (main.tex:337-346). allow_non_copula=true means the refusal in
        # require_copula_router was overridden on the command line.
        "allow_non_copula": bool(args.allow_non_copula),
        "router_mode": provenance["mode"],
        "copula_rank_max": provenance["copula_rank_max"],
        "score_rank0": "anchor_logits = S_t, main.tex:249-251 Eq. (4)",
        "score_corrected": "final_logits = S^(r)_t, main.tex:341-346 Eq. (8)",
        "gate_definition": "c_{tu*} = sigm(S_{u*} - S_t), main.tex:406-413 Eq. (10); "
                           "u* = argmax_{u<t} S_u over ALL old tasks, main.tex:393-399 "
                           "(no tau_g admissibility restriction)",
        "gate_threshold": 0.5,
        "skipped": skipped,
        "per_task": [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows],
        "total": total,
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(f"[gate] wrote {args.out}")


if __name__ == "__main__":
    main()
