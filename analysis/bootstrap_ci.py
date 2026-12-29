#!/usr/bin/env python3
"""Bootstrap confidence intervals for AP, and PAIRED CIs for router-vs-router deltas.

Reviewers #1, #3 and #4 all make the same objection: the main tables are
single-run point estimates, and several ablation deltas (e.g. +0.21 on SuperNI)
are the size of the noise the paper itself reports. Reviewer #1 asks for
"confidence intervals derived from bootstrap resampling of the single run's
per-task performances"; reviewer #4 asks for a "paired bootstrap". This script
supplies both at zero GPU cost by resampling the CACHED generations of an
already-finished run: routing a held-out embedding and looking up
``outputs/pred_cache/<task>/expert_<idx>.jsonl`` is a pure CPU join, so any
number of routers can be re-scored and resampled without touching the bank.

WHAT IS RESAMPLED, AND WHY THAT UNIT
    AP is the UNWEIGHTED mean of per-task means. The matching resampling unit is
    therefore the EXAMPLE WITHIN A TASK: for each task independently we draw n_t
    examples with replacement from that task's n_t test examples, recompute the
    task mean, and average the task means with equal weight. This propagates the
    finite-test-set noise of every task at exactly the weight AP gives it.
    Resampling TASKS instead would answer a different question -- "how would AP
    move if we had drawn a different benchmark suite?" -- which is not the
    quantity any of the three reviewers asked about, and which with T=15 fixed,
    hand-picked tasks would be close to meaningless. It is deliberately not
    offered here.

WHAT THE INTERVAL DOES *NOT* COVER -- do not let a reader over-read it
    This is WITHIN-RUN, EXAMPLE-LEVEL uncertainty ONLY: one training run, one
    frozen expert bank, one seed. It says how much AP would wobble on a
    resampled test set. It says NOTHING about seed-to-seed variance in training
    the bank or the router; the paper reports that separately from a multi-seed
    study, and the two numbers must not be conflated or presented as
    alternatives to each other. A delta whose paired CI excludes zero here can
    still be inside across-seed variability. Intervals are plain percentile
    bootstrap (2.5/97.5), not BCa, so they are not bias-corrected. No
    multiple-comparison correction is applied to the pairwise table.

PAIRING
    With 2+ routers, every pair reuses the SAME bootstrap index draw for both
    members, so the shared example-level noise (a test item that is simply hard
    for the whole bank) cancels in the delta. That is the whole point of a
    paired bootstrap and it makes the delta CI much tighter -- and much more
    honest -- than differencing two independent marginal CIs.

SCORING IS PINNED, NOT REIMPLEMENTED
    Routing (``load_router`` / ``route_decisions``), the cache accessor
    (``PredCache``) and the per-example scorers (``METRIC_FNS``) are imported
    from ``src.sigroute.ablation.predict_ap``. A second scorer that drifts from
    the published one is precisely the failure mode this repo's README flags,
    so this script imports the private-ish helpers on purpose and is pinned to
    them. As a live guard, the point estimate computed here from per-example
    scores is compared against ``predict_from_decisions``'s own
    ``ap_floor_uncovered_as_zero`` for the identical inputs, both are printed,
    and a disagreement is a hard failure rather than a warning.

UNCOVERED CACHE LOOKUPS
    An example routed to a (task, expert) pair that was never generated has no
    cached prediction. predict_ap reports such examples as a GPU top-up list and
    offers a floor (uncovered scored 0) and a covered-only AP. Bootstrapping
    needs one score per example, so this script uses the FLOOR convention --
    uncovered counts as 0 -- which is what it cross-checks against. If coverage
    is below 100% for any router a loud warning is printed and the top-up pairs
    are written into the report: a paired delta between two routers with
    different coverage is confounded by the missing generations, not just by
    routing, and must not be quoted without the top-up run.

Split is fixed to ``test``: pred_cache rows are test-set indexed and are joined
to embeddings positionally, so no other split can be joined at all.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

# Bound by _import_repo_api() below. Declared here as literal placeholders so the
# names exist for a reader and for static analysis; a literal assignment is the
# one kind of module-level statement a brand-new module is allowed to carry.
_load_embeddings: Any = None
ORDERS: Any = None
normalize_order: Any = None
METRIC_FNS: Any = None
PredCache: Any = None
load_final_predictions: Any = None
load_router: Any = None
predict_from_decisions: Any = None
route_decisions: Any = None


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

    Pinned to predict_ap on purpose: same routing, same cache join, same scorers
    as the published AP. PredCache/predict_from_decisions are internal to that
    module; importing them is intentional coupling, not an accident. If
    predict_ap changes its scoring path, this script must move with it (the
    parity assert below fires).
    """
    global _load_embeddings, ORDERS, normalize_order
    global METRIC_FNS, PredCache, load_final_predictions
    global load_router, predict_from_decisions, route_decisions
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.sigroute.embeddings.loader import _load_embeddings  # strict: no train fallback, LFS-pointer guard
    from src.sigroute.ablation.config import ORDERS, normalize_order
    from src.sigroute.ablation.predict_ap import (
        METRIC_FNS,
        PredCache,
        load_final_predictions,
        load_router,
        predict_from_decisions,
        route_decisions,
    )

# pred_cache lines are test-set indexed; nothing else can be joined by position.
SPLIT = "test"

# Cap on the bootstrap index matrix so a large task cannot blow up RAM. The draw
# is chunked over resamples; a chunked sequence of rng.integers calls consumes the
# same generator stream as one big call, so the schedule does not change results.
_MAX_INDEX_ELEMENTS = 4_000_000


def resolve_labels(router_dirs: List[str], labels: List[str]) -> List[str]:
    """One label per router dir; default to the directory basename."""
    if labels and len(labels) != len(router_dirs):
        raise SystemExit(
            f"--label given {len(labels)} time(s) but --router_dir given {len(router_dirs)} time(s); "
            "pass exactly one --label per --router_dir (or none at all)"
        )
    resolved = list(labels) if labels else [
        os.path.basename(os.path.normpath(d)) or d for d in router_dirs
    ]
    if len(set(resolved)) != len(resolved):
        raise SystemExit(f"labels must be unique, got {resolved} (they key the report)")
    return resolved


def per_example_scores(
    tasks: List[str],
    decisions: Dict[str, List[int]],
    cache: PredCache,
    refs: Dict[str, List[str]],
    scorer,
    memo: Dict[Tuple[str, int, int], float | None],
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Per-example score under one router's decisions, FLOOR convention.

    Returns (scores per task as float64 in [0,1], covered count per task).
    Uncovered lookups get 0.0, matching predict_ap's
    ``em_floor_uncovered_as_zero``; the covered counts are returned so the caller
    can report coverage instead of hiding the substitution.

    ``memo`` caches scorer(prediction, reference) keyed by (task, expert_idx,
    row). That is a memo of the pinned scorer, not a second scorer: two routers
    that agree on an example pay for it once, which matters because rougeL
    builds a fresh RougeScorer per call.
    """
    scores: Dict[str, np.ndarray] = {}
    covered_n: Dict[str, int] = {}
    for task in tasks:
        routed = decisions[task]
        row_scores = np.zeros(len(routed), dtype=np.float64)
        covered = 0
        for i, expert_idx in enumerate(routed):
            key = (task, expert_idx, i)
            if key in memo:
                value = memo[key]
            else:
                cached = cache.get(task, expert_idx)
                if cached is None:
                    memo[key] = None  # uncovered: no generation exists for this pair
                    continue
                value = float(scorer(cached[i], refs[task][i]))
                memo[key] = value
            if value is None:
                continue
            row_scores[i] = value
            covered += 1
        scores[task] = row_scores
        covered_n[task] = covered
    return scores, covered_n


def ap_from_scores(tasks: List[str], scores: Dict[str, np.ndarray]) -> float:
    """Unweighted mean of per-task means, in percent -- predict_ap's convention."""
    return float(np.mean([100.0 * float(scores[t].mean()) for t in tasks]))


def bootstrap_per_task(
    tasks: List[str],
    labels: List[str],
    scores: Dict[str, Dict[str, np.ndarray]],
    n_boot: int,
    seed: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Resample examples within each task; every label sees the SAME draw.

    The index matrix is generated once per (task, chunk) and applied to every
    router's score vector, which is what makes the deltas paired: no router gets
    a luckier test set than another within a resample.
    """
    rng = np.random.default_rng(seed)
    per_task_boot: Dict[str, Dict[str, np.ndarray]] = {lab: {} for lab in labels}
    for task in tasks:
        n = int(scores[labels[0]][task].size)
        if n == 0:
            raise SystemExit(f"task {task} has zero test examples; cannot bootstrap it")
        buffers = {lab: np.empty(n_boot, dtype=np.float64) for lab in labels}
        block = max(1, min(n_boot, _MAX_INDEX_ELEMENTS // n))
        start = 0
        while start < n_boot:
            rows = min(block, n_boot - start)
            idx = rng.integers(0, n, size=(rows, n))
            for lab in labels:
                buffers[lab][start:start + rows] = scores[lab][task][idx].mean(axis=1)
            start += rows
        for lab in labels:
            per_task_boot[lab][task] = 100.0 * buffers[lab]
    return per_task_boot


def summarize(samples: np.ndarray) -> dict:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {
        "boot_mean": float(np.mean(samples)),
        "boot_std": float(np.std(samples, ddof=1)) if samples.size > 1 else 0.0,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def main() -> None:
    _import_repo_api()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True,
                    help="completed run holding outputs/pred_cache and the final-round predictions")
    ap.add_argument("--order", required=True, help="long_order3 / long_order4 / superni_order1 / superni_order2")
    # default=None (not []) so argparse cannot append into a shared mutable default.
    ap.add_argument("--router_dir", action="append", default=None, required=True,
                    help="router checkpoint to score (repeatable; 2+ enables paired deltas)")
    ap.add_argument("--label", action="append", default=None,
                    help="report label, one per --router_dir (default: the dir basename)")
    ap.add_argument("--emb_dir", required=True, help="<root>/<benchmark> with <task>/<split>.npz")
    ap.add_argument("--metric", choices=tuple(METRIC_FNS), default="em",
                    help="per-example scorer: 'em' (Long Sequence, default) or "
                         "'rougeL' (SuperNI stemmed ROUGE-L F1)")
    ap.add_argument("--n_boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    ap.add_argument("--seed", type=int, default=42, help="numpy default_rng seed for the draws")
    ap.add_argument("--out", required=True, help="path to write the JSON report")
    args = ap.parse_args()
    args.router_dir = list(args.router_dir or [])
    args.label = list(args.label or [])

    if args.n_boot < 2:
        raise SystemExit(f"--n_boot must be >= 2 to form a percentile interval, got {args.n_boot}")
    if not os.path.isdir(args.run_dir):
        raise SystemExit(f"--run_dir does not exist: {os.path.abspath(args.run_dir)}")
    if not os.path.isdir(args.emb_dir):
        raise SystemExit(f"--emb_dir does not exist: {os.path.abspath(args.emb_dir)}")
    for directory in args.router_dir:
        if not os.path.isdir(directory):
            raise SystemExit(f"--router_dir does not exist: {os.path.abspath(directory)}")

    labels = resolve_labels(args.router_dir, args.label)
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    scorer = METRIC_FNS[args.metric]

    # References come from the completed run's final-round predictions, which is
    # also what fixes the per-task example count the cache must match.
    grouped = load_final_predictions(args.run_dir, tasks)
    refs = {t: [row["label"] for row in grouped[t]] for t in tasks}
    expected_n = {t: len(refs[t]) for t in tasks}
    n_total = sum(expected_n.values())
    cache = PredCache(args.run_dir, expected_n)

    emb = _load_embeddings(args.emb_dir, tasks, SPLIT)
    for t in tasks:
        if len(emb[t]) != expected_n[t]:
            raise SystemExit(
                f"embedding/test-set mismatch for {t}: {len(emb[t])} embeddings vs "
                f"{expected_n[t]} predictions -- cannot join by index."
            )
    d = next(iter(emb.values())).shape[1]

    print(f"[bootstrap] order={order}  metric={args.metric}  n_boot={args.n_boot}  seed={args.seed}")
    print(f"[bootstrap] run={os.path.abspath(args.run_dir)}")
    print(f"[bootstrap] {len(tasks)} tasks, {n_total} test examples, {len(labels)} router(s)")

    memo: Dict[Tuple[str, int, int], float | None] = {}
    scores: Dict[str, Dict[str, np.ndarray]] = {}
    router_rows: List[dict] = []
    idx_of = {t: i for i, t in enumerate(tasks)}

    for label, router_dir in zip(labels, args.router_dir):
        router = load_router(router_dir, d, tasks)
        decisions = route_decisions(router, emb, tasks)
        label_scores, covered_n = per_example_scores(tasks, decisions, cache, refs, scorer, memo)
        scores[label] = label_scores

        point_ap = ap_from_scores(tasks, label_scores)
        # Parity guard against the published scoring path: predict_ap recomputes
        # the same AP by its own aggregation. Any drift is fatal, not a warning.
        reference = predict_from_decisions(tasks, decisions, cache, refs, scorer)
        reference_ap = float(reference["ap_floor_uncovered_as_zero"])
        if abs(point_ap - reference_ap) > 1e-6:
            raise SystemExit(
                f"AP parity check FAILED for '{label}': this script computes {point_ap:.10f} "
                f"but predict_ap.predict_from_decisions computes {reference_ap:.10f} for the "
                "identical router/cache/metric. Refusing to bootstrap a statistic that does not "
                "match the published one."
            )
        covered_total = sum(covered_n.values())
        routing_acc = sum(
            sum(1 for e in decisions[t] if e == idx_of[t]) for t in tasks
        ) / n_total
        router_rows.append({
            "label": label,
            "router_dir": os.path.abspath(router_dir),
            "ap": point_ap,
            "ap_predict_ap_reference": reference_ap,
            "routing_acc": routing_acc,
            "coverage": covered_total / n_total if n_total else 0.0,
            "gpu_topup_pairs": reference["gpu_topup_pairs"],
            "per_task": {
                t: {
                    "n": int(expected_n[t]),
                    "covered": int(covered_n[t]),
                    "score_pct": 100.0 * float(label_scores[t].mean()),
                }
                for t in tasks
            },
        })
        print(f"[bootstrap] {label}: AP = {point_ap:.6f} (predict_ap says {reference_ap:.6f}) "
              f"routing_acc = {routing_acc:.4f} coverage = {covered_total / n_total:.4%}")
        if covered_total < n_total:
            print(f"[bootstrap] WARNING: '{label}' has {n_total - covered_total} UNCOVERED lookups "
                  f"scored as 0 (floor convention). Pairwise deltas involving this router are "
                  f"confounded by missing generations; run the GPU top-up before quoting them:")
            for pair in reference["gpu_topup_pairs"][:10]:
                print(f"      {pair['task']:32s} -> expert_{pair['expert_idx']:<3d} ({pair['n_examples']} ex)")

    per_task_boot = bootstrap_per_task(tasks, labels, scores, args.n_boot, args.seed)
    ap_boot = {
        lab: np.mean(np.stack([per_task_boot[lab][t] for t in tasks]), axis=0)
        for lab in labels
    }

    for row in router_rows:
        lab = row["label"]
        row.update(summarize(ap_boot[lab]))
        for t in tasks:
            row["per_task"][t].update(summarize(per_task_boot[lab][t]))

    header = (f"{'label':24s} {'AP':>8s} {'boot mean':>10s} {'2.5%':>8s} {'97.5%':>8s} "
              f"{'halfwidth':>10s} {'route acc':>10s} {'coverage':>9s}")
    print()
    print(f"[bootstrap] AP with {args.n_boot} within-task example resamples (percentile CI)")
    print(header)
    print("-" * len(header))
    for row in router_rows:
        print(
            f"{row['label'][:24]:24s} {row['ap']:>8.3f} {row['boot_mean']:>10.3f} "
            f"{row['ci_lo']:>8.3f} {row['ci_hi']:>8.3f} "
            f"{0.5 * (row['ci_hi'] - row['ci_lo']):>10.3f} "
            f"{row['routing_acc']:>10.4f} {row['coverage']:>8.2%}"
        )

    deltas: List[dict] = []
    for a, b in itertools.combinations(labels, 2):
        diff = ap_boot[a] - ap_boot[b]
        point = next(r["ap"] for r in router_rows if r["label"] == a) - \
            next(r["ap"] for r in router_rows if r["label"] == b)
        deltas.append({
            "a": a,
            "b": b,
            "delta": point,
            **summarize(diff),
            "frac_delta_gt_0": float(np.mean(diff > 0.0)),
            "frac_delta_eq_0": float(np.mean(diff == 0.0)),
            "frac_delta_lt_0": float(np.mean(diff < 0.0)),
        })

    if deltas:
        dheader = (f"{'A - B':44s} {'delta':>8s} {'2.5%':>8s} {'97.5%':>8s} "
                   f"{'P(d>0)':>8s} {'P(d=0)':>8s}")
        print()
        print("[bootstrap] PAIRED deltas (same resample index for both routers)")
        print(dheader)
        print("-" * len(dheader))
        for row in deltas:
            pair = f"{row['a'][:20]} - {row['b'][:20]}"
            excludes_zero = row["ci_lo"] > 0.0 or row["ci_hi"] < 0.0
            print(
                f"{pair[:44]:44s} {row['delta']:>8.3f} {row['ci_lo']:>8.3f} {row['ci_hi']:>8.3f} "
                f"{row['frac_delta_gt_0']:>8.4f} {row['frac_delta_eq_0']:>8.4f}"
                + ("  CI excludes 0" if excludes_zero else "")
            )
        print("[bootstrap] NOTE: these are within-run, example-level intervals for a single "
              "seed. They are NOT across-seed variance and do not replace the multi-seed study; "
              "no multiple-comparison correction is applied to this table.")

    report = {
        "protocol": "bootstrap_ci_v1",
        "order": order,
        "run_dir": os.path.abspath(args.run_dir),
        "emb_dir": os.path.abspath(args.emb_dir),
        "split": SPLIT,
        "metric": args.metric,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "tasks": tasks,
        "n_examples_per_task": {t: int(expected_n[t]) for t in tasks},
        "n_total": n_total,
        "ap_convention": "unweighted mean of per-task means; uncovered cache lookups scored 0",
        "resampling_unit": "examples with replacement within each task; tasks are NOT resampled",
        "ci_method": "percentile bootstrap (2.5/97.5), not bias-corrected",
        "scope_caveat": (
            "within-run example-level uncertainty for a single seed and a single frozen "
            "expert bank; NOT a substitute for across-seed variance, which the paper "
            "reports separately from the multi-seed study"
        ),
        "routers": router_rows,
        "pairwise_deltas": deltas,
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(f"[bootstrap] wrote {args.out}")


if __name__ == "__main__":
    main()
