#!/usr/bin/env python3
"""Routing error as a function of the number of observed tasks t.

Answers the reviewer question "what happens as T grows?" without retraining
anything: a continual run checkpoints its router after every round at
``<run>/outputs/<r>-<task_r>/saved_weights``, and the round-r checkpoint holds
exactly the signatures of tasks[0..r-1]. Replaying the held-out embeddings of
those r tasks through that checkpoint gives the routing error the system would
have made had the sequence stopped at round r. Sweeping r yields the curve.

This is 0-GPU: it loads stored signatures and scores cached embeddings. It never
touches the expert bank, so the curve is a pure property of the router.

Because a task's signature is frozen when it arrives and later rounds only
append candidates, an example of an old task can change route only when a newly
added task captures part of its support. The report therefore also splits each
round's errors into old-to-new captures (routed to a later expert) and
new-to-old (routed to an earlier one), which is the direction decomposition used
in the paper's mechanism analysis.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.sigroute.embeddings.loader import _load_embeddings  # strict: no train fallback, LFS-pointer guard
from src.sigroute.ablation.predict_ap import load_router, route_decisions
from src.sigroute.ablation.config import ORDERS, normalize_order


def round_dir(run_dir: str, round_number: int, task: str) -> str:
    return os.path.join(run_dir, "outputs", f"{round_number}-{task}", "saved_weights")


def evaluate_round(
    run_dir: str,
    tasks_seen: List[str],
    round_number: int,
    emb: Dict[str, np.ndarray],
    d: int,
) -> dict:
    """Route every seen task's test split through the round-r router snapshot."""
    directory = round_dir(run_dir, round_number, tasks_seen[-1])
    if not os.path.isfile(os.path.join(directory, "tbdpen_stats.npz")):
        raise SystemExit(f"missing round-{round_number} router checkpoint: {directory}")
    # load_router asserts the stored signature order equals the requested list,
    # which is the causal guarantee we want: round r must know exactly r tasks.
    router = load_router(directory, d, tasks_seen)
    decisions = route_decisions(router, {t: emb[t] for t in tasks_seen}, tasks_seen)

    per_task: Dict[str, dict] = {}
    errors = old_to_new = new_to_old = total = 0
    for owner, task in enumerate(tasks_seen):
        routed = np.asarray(decisions[task])
        n = int(routed.size)
        wrong = int(np.sum(routed != owner))
        later = int(np.sum(routed > owner))
        earlier = int(np.sum(routed < owner))
        per_task[task] = {
            "n": n,
            "errors": wrong,
            "accuracy": 100.0 * (n - wrong) / n if n else 0.0,
            "old_to_new": later,
            "new_to_old": earlier,
        }
        errors += wrong
        old_to_new += later
        new_to_old += earlier
        total += n

    macro = float(np.mean([row["accuracy"] for row in per_task.values()])) if per_task else 0.0
    return {
        "round": round_number,
        "n_tasks_seen": len(tasks_seen),
        "new_task": tasks_seen[-1],
        "n_examples": total,
        "errors": errors,
        "error_rate_pct": 100.0 * errors / total if total else 0.0,
        "micro_accuracy": 100.0 * (total - errors) / total if total else 0.0,
        "macro_accuracy": macro,
        "old_to_new": old_to_new,
        "new_to_old": new_to_old,
        "router_dir": os.path.abspath(directory),
        "per_task": per_task,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True,
                    help="run holding per-round router checkpoints under outputs/<r>-<task>/saved_weights")
    ap.add_argument("--order", required=True, help="long_order3 / long_order4 / superni_order1 / superni_order2")
    ap.add_argument("--emb_dir", required=True, help="<root>/<benchmark> with <task>/<split>.npz")
    ap.add_argument("--split", choices=("test",), default="test",
                    help="signatures are fit on train; the curve is measured on held-out test")
    ap.add_argument("--max_round", type=int, default=0,
                    help="stop after this round (0 = all rounds); useful for a partial run")
    ap.add_argument("--out", required=True, help="path to write the JSON report")
    args = ap.parse_args()

    tasks = list(ORDERS[normalize_order(args.order)])
    emb = _load_embeddings(args.emb_dir, tasks, args.split)
    d = next(iter(emb.values())).shape[1]

    last_round = len(tasks) if args.max_round <= 0 else min(args.max_round, len(tasks))
    rows = [
        evaluate_round(args.run_dir, tasks[:r], r, emb, d)
        for r in range(1, last_round + 1)
    ]

    header = f"{'t':>3s} {'new task':28s} {'N':>7s} {'err':>6s} {'err%':>7s} {'micro%':>8s} {'old→new':>8s} {'new→old':>8s}"
    print(f"[curve] order={normalize_order(args.order)}  run={os.path.abspath(args.run_dir)}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['n_tasks_seen']:>3d} {row['new_task'][:28]:28s} {row['n_examples']:>7d} "
            f"{row['errors']:>6d} {row['error_rate_pct']:>6.3f}% {row['micro_accuracy']:>7.3f}% "
            f"{row['old_to_new']:>8d} {row['new_to_old']:>8d}"
        )

    final = rows[-1]
    print(f"[curve] final round: {final['errors']}/{final['n_examples']} errors "
          f"({final['error_rate_pct']:.3f}%), macro acc {final['macro_accuracy']:.3f}%")

    report = {
        "protocol": "routing_error_curve_v1",
        "order": normalize_order(args.order),
        "run_dir": os.path.abspath(args.run_dir),
        "emb_dir": os.path.abspath(args.emb_dir),
        "split": args.split,
        "tasks": tasks,
        "rounds": rows,
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(f"[curve] wrote {args.out}")


if __name__ == "__main__":
    main()
