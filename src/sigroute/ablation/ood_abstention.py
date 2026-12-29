#!/usr/bin/env python3
"""OOD abstention analysis via a threshold on the corrected routing score S^(r).

Given a leave-one-out SigRoute router (fitted on every task in an order EXCEPT
one held-out task) and held-out-split embeddings for the trained (in-distribution,
ID) tasks plus the held-out (out-of-distribution, OOD) task, this script:

  1. Routes every ID and OOD example through ``router.route_debug`` and reads
     the tilt-corrected final routing logits (``dbg['final_logits']``). The
     per-example score is S^(r) = max_j final_logits[:, j] — the router's
     confidence in its own best-scoring expert.
  2. Sweeps a threshold grid over the pooled S^(r) range and, per threshold,
     reports: the ID abstention rate (fraction of ID examples with S^(r) below
     the threshold), the OOD abstention rate (= OOD detection rate), and the
     routing accuracy among ID examples that are NOT abstained.
  3. Computes the AUROC of the detector score (-S^(r)) for separating OOD from
     ID examples, via a manual rank-based (Mann-Whitney U) estimator — no new
     dependency.

This script only calls ``router.load`` + ``router.route_debug``; it edits
nothing and trains nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO_ROOT)

from src.sigroute.embeddings.loader import _load_embeddings  # strict: no train fallback, LFS-pointer guard
from src.sigroute.ablation.predict_ap import load_router
from src.sigroute.ablation.config import ORDERS, normalize_order


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-indexed), ties resolved by the mean rank of the tie block."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0  # 1-indexed positions [i+1, j+1]
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float | None:
    """AUROC = P(pos_score > neg_score) via the rank-sum (Mann-Whitney U) identity.

    ``pos_scores`` is the "positive"/detected class (here: OOD, under detector
    score -S). Ties contribute 0.5 credit automatically via averaged ranks.
    """
    n_neg, n_pos = len(neg_scores), len(pos_scores)
    if n_neg == 0 or n_pos == 0:
        return None
    combined = np.concatenate([np.asarray(neg_scores, dtype=np.float64),
                                np.asarray(pos_scores, dtype=np.float64)])
    ranks = _rankdata(combined)
    rank_sum_pos = float(ranks[n_neg:].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _score_task(router, H: np.ndarray, score_type: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (S^(r) per example, routed task_id per example) for one task's embeddings."""
    dbg = router.route_debug(np.asarray(H, dtype=np.float32))
    if score_type != "final_logit":
        raise SystemExit(f"unsupported --score_type {score_type!r}; only 'final_logit' is implemented")
    final_logits = np.asarray(dbg["final_logits"], dtype=np.float64)
    S = final_logits.max(axis=1)
    routed = np.asarray(dbg["task_ids"])
    return S, routed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router_dir", required=True,
                    help="leave-one-out router checkpoint dir (holds tbdpen_stats.npz)")
    ap.add_argument("--emb_dir", required=True, help="<root>/<benchmark> holding <task>/<split>.npz")
    ap.add_argument("--order", required=True,
                    help="long_order3 / long_order4 / superni_order1 / superni_order2")
    ap.add_argument("--held_out_task", required=True,
                    help="task excluded from router training (OOD probe); must be in --order")
    ap.add_argument("--split", choices=("test",), default="test",
                    help="held-out embedding split (only test is index-aligned for scoring)")
    ap.add_argument("--score_type", choices=("final_logit",), default="final_logit",
                    help="routing score S^(r) used for abstention; only the tilt-corrected "
                         "final logit is currently implemented")
    ap.add_argument("--n_thresholds", type=int, default=51,
                    help="number of grid points swept over the pooled S^(r) range")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tasks_all = list(ORDERS[normalize_order(args.order)])
    held_out = str(args.held_out_task)
    if held_out not in tasks_all:
        raise SystemExit(
            f"--held_out_task {held_out!r} is not part of order {args.order!r}: {tasks_all}"
        )
    id_tasks = [t for t in tasks_all if t != held_out]

    emb = _load_embeddings(args.emb_dir, id_tasks + [held_out], args.split)
    d = next(iter(emb.values())).shape[1]
    router = load_router(args.router_dir, d, id_tasks)

    per_task_stats: Dict[str, dict] = {}
    id_scores_list: List[np.ndarray] = []
    id_correct_list: List[np.ndarray] = []
    for t in id_tasks:
        S, routed = _score_task(router, emb[t], args.score_type)
        correct = (routed == t).astype(np.float64)
        id_scores_list.append(S)
        id_correct_list.append(correct)
        per_task_stats[t] = {
            "role": "id",
            "n": int(len(S)),
            "mean": float(S.mean()),
            "std": float(S.std()),
            "min": float(S.min()),
            "max": float(S.max()),
            "routing_acc": float(correct.mean()),
        }
    id_scores = np.concatenate(id_scores_list) if id_scores_list else np.array([])
    id_correct = np.concatenate(id_correct_list) if id_correct_list else np.array([])

    ood_scores, _ = _score_task(router, emb[held_out], args.score_type)
    per_task_stats[held_out] = {
        "role": "ood",
        "n": int(len(ood_scores)),
        "mean": float(ood_scores.mean()) if len(ood_scores) else None,
        "std": float(ood_scores.std()) if len(ood_scores) else None,
        "min": float(ood_scores.min()) if len(ood_scores) else None,
        "max": float(ood_scores.max()) if len(ood_scores) else None,
    }

    pooled = np.concatenate([id_scores, ood_scores])
    if len(pooled) == 0:
        raise SystemExit("no ID or OOD examples to score")
    lo, hi = float(pooled.min()), float(pooled.max())
    n_thresholds = max(1, int(args.n_thresholds))
    thresholds = (
        np.linspace(lo, hi, n_thresholds) if hi > lo and n_thresholds > 1 else np.array([lo])
    )

    sweep = []
    for tau in thresholds:
        tau = float(tau)
        id_abstain = id_scores < tau
        ood_abstain = ood_scores < tau
        id_abstention_rate = float(id_abstain.mean()) if len(id_scores) else 0.0
        ood_abstention_rate = float(ood_abstain.mean()) if len(ood_scores) else 0.0
        non_abstained = ~id_abstain
        n_non_abstained = int(non_abstained.sum())
        routing_acc = float(id_correct[non_abstained].mean()) if n_non_abstained else None
        sweep.append({
            "threshold": tau,
            "id_abstention_rate": id_abstention_rate,
            "ood_abstention_rate_detection": ood_abstention_rate,
            "n_id_non_abstained": n_non_abstained,
            "routing_acc_non_abstained_id": routing_acc,
        })

    # Detector score is -S^(r): larger => more likely OOD. Positive class = OOD.
    auc = _auroc(neg_scores=-id_scores, pos_scores=-ood_scores)

    report = {
        "router_dir": os.path.abspath(args.router_dir),
        "emb_dir": os.path.abspath(args.emb_dir),
        "order": normalize_order(args.order),
        "held_out_task": held_out,
        "id_tasks": id_tasks,
        "split": args.split,
        "score_type": args.score_type,
        "n_id_examples": int(len(id_scores)),
        "n_ood_examples": int(len(ood_scores)),
        "per_task_score_stats": per_task_stats,
        "auroc_neg_score_ood_vs_id": auc,
        "threshold_sweep": sweep,
    }

    print(f"[ood-abstention] held_out={held_out} id_tasks={len(id_tasks)} "
          f"n_id={len(id_scores)} n_ood={len(ood_scores)}")
    print(f"[ood-abstention] AUROC(-S) OOD-vs-ID detector = "
          f"{auc:.4f}" if auc is not None else "[ood-abstention] AUROC(-S): n/a (empty class)")

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
        print(f"[ood-abstention] wrote {args.out}")


if __name__ == "__main__":
    main()
