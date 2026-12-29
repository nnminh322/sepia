#!/usr/bin/env python3
"""Routing oracle gap and its two-factor decomposition, from cached predictions.

The paper's risk-decomposition equation defines the expected loss difference
from task-ID oracle inference as a sum, over non-oracle experts, of
Pr[route = t | U = u] times the conditional loss difference given that
misroute. This script turns that definition into a reported number: it never
runs the model, it only replays cached generations through the router's
routing decisions (the same convention as
``src.sigroute.ablation.predict_ap``), so it is 0-GPU.

Two numbers are produced:
  1. oracle_gap = oracle_AP - routed_AP, overall and per task, where both AP
     values are scored by ``predict_from_decisions`` so the EM/normalization
     conventions match exactly (routed AP: the ablation router's decisions;
     oracle AP: every task forced onto its own expert).
  2. A per-task two-factor decomposition of that gap:
       (a) misroute_rate  = fraction of task u's test examples the router
                             sends to some expert t != u
       (b) conditional_gap = mean, over ONLY the misrouted examples, of
                             EM(own/oracle expert) - EM(routed expert)
     misroute_rate * conditional_gap approximates task u's contribution to
     oracle_gap[u]; both factors and the actual per-task gap are reported
     side by side so a reader can see how well the decomposition accounts
     for it. This is an approximation (see NOTES in the module docstring
     of predict_ablation_ap: routed AP uses covered-only denominators that
     can differ per task from n), not an algebraic identity.

HONESTY GUARD: pred_cache is a per-(task, expert) file; a lookup either
returns the full cached test set or is entirely absent. Any (task, expert)
pair absent from pred_cache is reported as an explicit GPU top-up entry and
EXCLUDED from every average (AP, misroute conditional_gap) rather than being
silently scored as wrong.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.sigroute.embeddings.loader import _load_embeddings  # strict: no train fallback, LFS-pointer guard
from src.sigroute.evaluation.metrics_text import exact_match_score
from src.sigroute.ablation.predict_ap import (
    PredCache,
    load_final_predictions,
    load_router,
    predict_from_decisions,
    route_decisions,
)
from src.sigroute.ablation.config import ORDERS, normalize_order


def _accumulate(topup: Dict[tuple, int], task: str, expert_idx: int, n: int = 1) -> None:
    key = (task, expert_idx)
    topup[key] = topup.get(key, 0) + n


def _topup_list(topup: Dict[tuple, int]) -> List[dict]:
    return [
        {"task": t, "expert_idx": e, "n_examples": c}
        for (t, e), c in sorted(topup.items(), key=lambda kv: -kv[1])
    ]


def decompose_gap(
    tasks: List[str],
    decisions: Dict[str, List[int]],
    cache: "PredCache",
    refs: Dict[str, List[str]],
    routed_per_task: dict,
    oracle_per_task: dict,
) -> dict:
    """Per-task misroute_rate x conditional_gap decomposition.

    Only walks the misrouted examples of each task; the diagonal (task,
    own-expert) cache is loaded once per task and every distinct routed
    expert used for that task is loaded once (PredCache memoizes internally
    so re-lookups are free).
    """
    idx_of = {t: i for i, t in enumerate(tasks)}
    decomposition_topup: Dict[tuple, int] = {}
    per_task: Dict[str, dict] = {}

    for t in tasks:
        oracle_idx = idx_of[t]
        n = len(refs[t])
        oracle_arr = cache.get(t, oracle_idx)
        routed_list = decisions[t]
        misroute_positions = [i for i in range(n) if routed_list[i] != oracle_idx]
        misroute_rate = len(misroute_positions) / n if n else 0.0

        diffs: List[float] = []
        skipped = 0
        if oracle_arr is None:
            # Whole diagonal missing: no misrouted example in this task can
            # be scored against its oracle prediction.
            skipped = len(misroute_positions)
            _accumulate(decomposition_topup, t, oracle_idx, n=len(misroute_positions))
        else:
            for i in misroute_positions:
                routed_e = routed_list[i]
                routed_arr = cache.get(t, routed_e)
                if routed_arr is None:
                    skipped += 1
                    _accumulate(decomposition_topup, t, routed_e)
                    continue
                oracle_em = exact_match_score(oracle_arr[i], refs[t][i])
                routed_em = exact_match_score(routed_arr[i], refs[t][i])
                diffs.append(float(oracle_em) - float(routed_em))

        conditional_gap = 100.0 * float(np.mean(diffs)) if diffs else None
        product_ab = (misroute_rate * conditional_gap) if conditional_gap is not None else None

        oracle_em_covered = oracle_per_task[t]["em_covered_only"]
        routed_em_covered = routed_per_task[t]["em_covered_only"]
        actual_gap = (
            oracle_em_covered - routed_em_covered
            if oracle_em_covered is not None and routed_em_covered is not None
            else None
        )

        per_task[t] = {
            "misroute_rate": misroute_rate,
            "n_misrouted": len(misroute_positions),
            "n_misrouted_scored": len(diffs),
            "n_misrouted_skipped_missing_cache": skipped,
            "conditional_gap": conditional_gap,
            "product_misroute_x_conditional": product_ab,
            "actual_gap_covered_only": actual_gap,
            "oracle_em_covered_only": oracle_em_covered,
            "routed_em_covered_only": routed_em_covered,
            "oracle_diagonal_cached": oracle_arr is not None,
        }

    return {"per_task": per_task, "decomposition_topup_pairs": _topup_list(decomposition_topup)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True, help="bank with outputs/pred_cache and final predict_predictions.jsonl")
    ap.add_argument("--order", required=True, help="long_order3 / long_order4 / superni_order1 / superni_order2")
    ap.add_argument("--router_dir", required=True, help="router checkpoint to evaluate (tbdpen_stats.npz inside)")
    ap.add_argument("--emb_dir", required=True, help="<root>/<benchmark> with <task>/<split>.npz")
    ap.add_argument("--split", choices=("test",), default="test",
                     help="pred_cache rows are test-indexed, so only test embeddings can be joined")
    ap.add_argument("--out", required=True, help="path to write the JSON report")
    args = ap.parse_args()

    tasks = list(ORDERS[normalize_order(args.order)])
    idx_of = {t: i for i, t in enumerate(tasks)}

    grouped = load_final_predictions(args.run_dir, tasks)
    refs = {t: [row["label"] for row in grouped[t]] for t in tasks}
    expected_n = {t: len(refs[t]) for t in tasks}
    cache = PredCache(args.run_dir, expected_n)

    emb = _load_embeddings(args.emb_dir, tasks, args.split)
    for t in tasks:
        if len(emb[t]) != expected_n[t]:
            raise SystemExit(
                f"embedding/test-set mismatch for {t}: {len(emb[t])} embeddings vs "
                f"{expected_n[t]} predictions -- cannot join by index."
            )
    d = next(iter(emb.values())).shape[1]

    router = load_router(args.router_dir, d, tasks)
    decisions = route_decisions(router, emb, tasks)
    oracle_decisions = {t: [idx_of[t]] * expected_n[t] for t in tasks}

    routed_pred = predict_from_decisions(tasks, decisions, cache, refs)
    oracle_pred = predict_from_decisions(tasks, oracle_decisions, cache, refs)

    routed_ap = routed_pred["ap_covered_only"]
    oracle_ap = oracle_pred["ap_covered_only"]
    oracle_gap = (oracle_ap - routed_ap) if (routed_ap is not None and oracle_ap is not None) else None

    decomposition = decompose_gap(tasks, decisions, cache, refs, routed_pred["per_task"], oracle_pred["per_task"])

    # Merge every source of missing (task, expert) pairs into one coverage
    # section: routed decisions, forced-oracle decisions, and the
    # decomposition's own misrouted-subset lookups (a strict subset of the
    # union of the first two, kept separate for transparency).
    combined_topup: Dict[tuple, int] = {}
    for entry in routed_pred["gpu_topup_pairs"] + oracle_pred["gpu_topup_pairs"]:
        _accumulate(combined_topup, entry["task"], entry["expert_idx"], entry["n_examples"])

    report = {
        "run_dir": os.path.abspath(args.run_dir),
        "order": normalize_order(args.order),
        "router_dir": os.path.abspath(args.router_dir),
        "emb_dir": os.path.abspath(args.emb_dir),
        "split": args.split,
        "tasks": tasks,
        "n_total": sum(expected_n.values()),
        "overall": {
            "routed_ap_covered_only": routed_ap,
            "oracle_ap_covered_only": oracle_ap,
            "oracle_gap": oracle_gap,
            "routed_total_coverage": routed_pred["total_coverage"],
            "oracle_total_coverage": oracle_pred["total_coverage"],
        },
        "coverage": {
            "routed_gpu_topup_pairs": routed_pred["gpu_topup_pairs"],
            "oracle_gpu_topup_pairs": oracle_pred["gpu_topup_pairs"],
            "combined_gpu_topup_pairs": _topup_list(combined_topup),
            "decomposition_gpu_topup_pairs": decomposition["decomposition_topup_pairs"],
        },
        "per_task": decomposition["per_task"],
    }

    print(f"[oracle-gap] order={report['order']}  tasks={len(tasks)}  n_total={report['n_total']}")
    if routed_ap is not None and oracle_ap is not None:
        print(f"[oracle-gap] routed_AP (covered-only) = {routed_ap:.2f}")
        print(f"[oracle-gap] oracle_AP (covered-only)  = {oracle_ap:.2f}")
        print(f"[oracle-gap] oracle_gap                = {oracle_gap:.2f}")
    else:
        print("[oracle-gap] WARNING: routed_AP or oracle_AP is undefined (zero cache coverage) -- see coverage.")
    n_topup_pairs = len(report["coverage"]["combined_gpu_topup_pairs"])
    n_topup_ex = sum(p["n_examples"] for p in report["coverage"]["combined_gpu_topup_pairs"])
    print(f"[oracle-gap] combined GPU top-up: {n_topup_pairs} (task,expert) pairs, {n_topup_ex} generations")

    header = f"{'task':30s} {'misroute%':>10s} {'cond_gap':>10s} {'a*b':>8s} {'actual_gap':>11s} {'oracle_em':>10s} {'routed_em':>10s}"
    print(header)
    print("-" * len(header))
    for t in tasks:
        row = report["per_task"][t]
        def fmt(x: Optional[float], suffix: str = "") -> str:
            return f"{x:.2f}{suffix}" if x is not None else "n/a"
        print(
            f"{t:30s} {fmt(100.0 * row['misroute_rate'], '%'):>10s} "
            f"{fmt(row['conditional_gap']):>10s} {fmt(row['product_misroute_x_conditional']):>8s} "
            f"{fmt(row['actual_gap_covered_only']):>11s} {fmt(row['oracle_em_covered_only']):>10s} "
            f"{fmt(row['routed_em_covered_only']):>10s}"
        )

    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(f"[oracle-gap] wrote {args.out}")


if __name__ == "__main__":
    main()
