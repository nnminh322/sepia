#!/usr/bin/env python3
"""Routing diagnostics for GeoLoRA (serves experiments E2 / E6 / E8).

Given a trained T-BDPEN router and per-task labelled embeddings, computes:
  * overall + per-task ROUTING (slot) accuracy                          — E2
  * the true-task x routed-task confusion matrix                        — E2/E8
  * arrival-ordered misroute mass split into the reclaimable LOWER
    triangle (u<t: old query -> newer expert) vs the irreducible UPPER
    triangle (u>t: query -> frozen older expert)                        — E6/E8

The lower/upper split is exactly Directed Reclaimability's premise: only
lower-triangle misroutes are fixable from the expert side.

Usage:
  python analyze_routing.py --router_dir <run>/sepia_router \
      --emb_dir data/embeddings_t5/<model>/<benchmark> \
      --tasks taskA,taskB,taskC --split test [--out report.json]

Also importable: ``routing_report(router, emb_by_task, task_order)``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

# The two library helpers live under ``src/`` so that modules inside ``src/``
# never import a CLI script to reach them.  This file is a plain script in
# analysis/, so the repository root has to be put on sys.path before they can be
# imported -- at the old location the script's own directory was the repo root
# and sys.path[0] covered it.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sigroute.embeddings.loader import _load_embeddings, routing_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--router_dir", required=True, help="saved T-BDPEN router dir")
    ap.add_argument("--emb_dir", required=True, help="<root>/<benchmark> holding <task>/<split>.npz")
    ap.add_argument("--tasks", required=True, help="comma-separated arrival order")
    ap.add_argument(
        "--split",
        choices=("train", "dev", "test"),
        default="test",
        help="embedding split to score; defaults to held-out test and never falls back to train",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from src.sigroute.router.router import TBDPENRouter

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if not tasks:
        raise SystemExit("--tasks must contain at least one task")
    if len(set(tasks)) != len(tasks):
        raise SystemExit("--tasks contains duplicate task IDs")
    emb = _load_embeddings(args.emb_dir, tasks, args.split)
    if args.split == "train":
        print(
            "[analyze_routing] WARNING: --split train is an in-sample fit diagnostic, "
            "not evidence of held-out routing generalization.",
            file=sys.stderr,
        )
    d = next(iter(emb.values())).shape[1]
    stats_npz = os.path.join(args.router_dir, "tbdpen_stats.npz")
    if not os.path.exists(stats_npz):
        raise SystemExit(
            f"router not found: {stats_npz}\n"
            f"  (TBDPENRouter.load() silently no-ops on a missing dir -> empty router -> argmax crash)\n"
            f"  Check the run name / workspace: ls outputs/logs_and_outputs/ ; the router is saved next to the\n"
            f"  LAST task's lora weights, e.g. outputs/logs_and_outputs/<run>/outputs/15-<last_task>/saved_weights"
        )
    # Router checkpoints do not serialize this runtime flag.  Force eval-mode
    # routing so residual-MLP dropout cannot make an offline score stochastic.
    router = TBDPENRouter(d=d, device="cpu", deterministic_inference=True)
    router.load(args.router_dir)
    if not router.signatures:
        raise SystemExit(f"router loaded from {args.router_dir} but has 0 task signatures")
    router_tasks = [str(task) for task in router.signatures]
    if router_tasks != tasks:
        raise SystemExit(
            "router/task order mismatch; refusing to report a partial or directionally "
            "incorrect score:\n"
            f"  router order:    {router_tasks}\n"
            f"  requested order: {tasks}"
        )
    rep = routing_report(router, emb, tasks)
    rep.update(
        {
            "embedding_split": args.split,
            "embedding_dir": os.path.abspath(args.emb_dir),
            "router_dir": os.path.abspath(args.router_dir),
            "macro_routing_acc": float(
                np.mean([task_result["acc"] for task_result in rep["per_task"].values()])
            ),
        }
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "confusion"}, indent=2, ensure_ascii=False))
    print("confusion (true x routed):")
    for row in rep["confusion"]:
        print("  ", row)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
        print(f"[analyze_routing] wrote {args.out}")


if __name__ == "__main__":
    main()
