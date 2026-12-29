#!/usr/bin/env python3
"""
Recompute CORRECT macro continual scores from ALREADY-SAVED predictions — no retrain.

The buggy eval mislabeled cumulative-group (micro) scores as per-task. BUT the routed
per-sample predictions were saved each round in ``predict_<task>.jsonl`` with every
sample's true ``Dataset`` (task). The generation was correct (router-routed); only the
aggregation was wrong. So we just re-group those saved predictions by task → true
per-task (macro) scores → rebuild each round's ``all_results.json`` → print corrected
Cl / Fgt / Fwt / Bwt.

For round N (dir ``<N>-<T>``), the CURRENT task's file ``predict_<T>.jsonl`` already
holds the FULL cumulative (all seen tasks) predictions — exactly one row of the matrix.

Usage:  python rescore.py <run_name> [base_dir]
Then the printed metrics ARE the corrected ones (this also overwrites all_results.json,
so ``python score.py <run_name> <run_name>`` will now agree).
"""

from __future__ import annotations

import json
import os
import sys

# was <this dir>/../src, i.e. src/sigroute/src — a directory that has never existed,
# so `python src/sigroute/evaluation/rescore.py` died on the imports below. The
# anchor has to be the repository root, 3 directories up from this file.
sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
)
from src.sigroute.evaluation.metrics_text import compute_grouped_metrics  # noqa: E402
from src.sigroute.evaluation.metrics_cl import cal_continue_learning_metrics, _metric_key  # noqa: E402


def _find_base_dir(run_name: str):
    """The one canonical run root, anchored at the repository root.

    The old candidate chain ["outputs/logs_and_outputs", "../logs_and_outputs",
    "/kaggle/working/logs_and_outputs"] silently rescored a pre-refactor run when
    the current one was missing. Same reasoning as
    src/sigroute/evaluation/metrics_cl.py::_find_base_dir.
    """
    root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    canonical = os.path.join(root, "outputs", "logs_and_outputs")
    if os.path.isdir(os.path.join(canonical, run_name)):
        return canonical
    return None


def _round_jsonl(round_dir: str, task: str):
    """The file holding this round's full cumulative predictions."""
    for fname in (f"predict_{task}.jsonl", "predict_predictions.jsonl"):
        p = os.path.join(round_dir, fname)
        if os.path.exists(p):
            return p
    return None


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python rescore.py <run_name> [base_dir]")
        sys.exit(1)
    run_name = sys.argv[1]
    base_dir = sys.argv[2] if len(sys.argv) > 2 else _find_base_dir(run_name)
    if not base_dir or not os.path.isdir(os.path.join(base_dir, run_name)):
        print(f"[ERROR] cannot find outputs/logs_and_outputs/{run_name}")
        sys.exit(1)

    out_root = os.path.join(base_dir, run_name, "outputs")
    task_order = open(os.path.join(out_root, "task_order.txt")).read().strip().split(",")
    print(f"[rescore] {run_name}: {len(task_order)} tasks, base={base_dir}")

    for i, task in enumerate(task_order):
        round_dir = os.path.join(out_root, f"{i+1}-{task}")
        jsonl = _round_jsonl(round_dir, task)
        if jsonl is None:
            print(f"[WARN] no predictions file in {round_dir}; round {i+1} left as-is")
            continue
        preds, refs, groups = [], [], []
        with open(jsonl, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                preds.append(o["prediction"])
                refs.append(o["label"])
                groups.append(o["Dataset"])
        grouped = compute_grouped_metrics(preds, refs, groups)
        all_results = {}
        for j in range(i + 1):
            tj = task_order[j]
            all_results[f"predict_eval_rougeL_for_{tj}"] = grouped.get(f"eval_rougeL_for_{tj}", 0.0)
            all_results[f"predict_exact_match_for_{tj}"] = grouped.get(f"exact_match_for_{tj}", 0.0)
        with open(os.path.join(round_dir, "all_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"[rescore] round {i+1:>2} {task}: {len(preds)} preds over {len(set(groups))} tasks")

    # rebuild the matrix from the corrected per-round files + print macro metrics
    scores = []
    for i in range(len(task_order)):
        res_file = os.path.join(out_root, f"{i+1}-{task_order[i]}", "all_results.json")
        res = json.load(open(res_file)) if os.path.exists(res_file) else {}
        line = [res.get(_metric_key(run_name, task_order[j]), 0.0) for j in range(i + 1)]
        line += [0.0] * (len(task_order) - i - 1)
        scores.append(line)

    cl = cal_continue_learning_metrics(scores)
    print("\n[rescore] ===== CORRECTED (macro: per-task equal weight) =====")
    print(json.dumps(cl, indent=2))
    print("avg per round:", [round(sum(s[: i + 1]) / (i + 1), 2) for i, s in enumerate(scores)])
    print(f"\n[rescore] all_results.json rewritten — `python score.py {run_name} {run_name}` now agrees.")


if __name__ == "__main__":
    main()
