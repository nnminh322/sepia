"""
Continual-score aggregation CLI for SigRoute-T5 (self-contained, no external deps).

``python score.py <run_name> <single_path> [base_dir]`` reads each round's
``all_results.json`` (keys ``predict_eval_rougeL_for_<task>`` for SuperNI,
``predict_exact_match_for_<task>`` for Long_Sequence) and builds the continual
matrix → ``{Cl, Fgt, Fwt, Bwt}`` (same aggregation as the original score.py).

The per-task metric values themselves are produced by ``run_t5_sepia.py`` using the
shared ``src.sigroute.evaluation.metrics_text.compute_metrics`` (identical to the LLaMA
pipeline) —
this file only aggregates the saved JSON, so it has no rouge/metric dependency.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List


def cal_continue_learning_metrics(scores_array: List[List[float]]) -> dict:
    task_num = len(scores_array)
    Cl = sum(scores_array[-1]) / task_num

    fgt_list = []
    for t_idx in range(task_num - 1):
        history = [line[t_idx] for line in scores_array[:-1]]
        fgt_list.append(max(history) - scores_array[-1][t_idx])
    Fgt = (sum(fgt_list) / len(fgt_list)) if fgt_list else 0.0

    Fwt = sum(scores_array[i][i] for i in range(task_num)) / task_num
    Bwt = sum(scores_array[-1][i] - scores_array[i][i] for i in range(task_num)) / task_num
    return {"Cl": Cl, "Fgt": Fgt, "Fwt": Fwt, "Bwt": Bwt}


def _repo_root() -> str:
    # src/sigroute/evaluation/metrics_cl.py -> the repository root is 3 directories up.
    return os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )


def _find_base_dir(run_name: str, explicit_base_dir: str | None = None) -> str:
    if explicit_base_dir:
        return explicit_base_dir
    # ONE location, anchored at the repository root. The previous candidate chain
    # ["outputs/logs_and_outputs", "../logs_and_outputs",
    #  "/kaggle/working/logs_and_outputs"] was a silent fallback: with the run
    # absent from the correct directory but present in a pre-refactor one, it
    # scored THAT run and printed the numbers as if they were this run's. A
    # stale <root>/logs_and_outputs/ still exists on real machines, and
    # "../logs_and_outputs" reaches it whenever the cwd is <root>/outputs.
    canonical = os.path.join(_repo_root(), "outputs", "logs_and_outputs")
    if os.path.isdir(os.path.join(canonical, run_name)):
        return canonical
    # Not found. Say where it ISN'T, and name any stale copy instead of using it.
    print(f"[ERROR] run not found: {os.path.join(canonical, run_name)}")
    for stale in ("logs_and_outputs", os.path.join("..", "logs_and_outputs"),
                  "/kaggle/working/logs_and_outputs"):
        probe = os.path.join(_repo_root(), stale) if not os.path.isabs(stale) else stale
        if os.path.isdir(os.path.join(probe, run_name)):
            print(f"[ERROR] a run of that name exists at {os.path.join(probe, run_name)},")
            print("[ERROR] a PRE-REFACTOR location. It is NOT used automatically -- scoring")
            print("[ERROR] the wrong run silently is the failure this check exists to stop.")
            print("[ERROR] Pass --base-dir explicitly if you really mean that one.")
    sys.exit(1)


def _normalize_metric(metric: str | None) -> str | None:
    if metric is None or not str(metric).strip():
        return None
    key = str(metric).strip().lower().replace("-", "_")
    aliases = {
        "rougel": "eval_rougeL",
        "rouge_l": "eval_rougeL",
        "eval_rougel": "eval_rougeL",
        "eval_rouge_l": "eval_rougeL",
        "exact_match": "exact_match",
        "eval_exact_match": "exact_match",
        "em": "exact_match",
    }
    if key not in aliases:
        raise ValueError(
            f"Unsupported metric override {metric!r}; use eval_rougeL/rougeL or exact_match"
        )
    return aliases[key]


def _metric_key(run_name: str, task: str, metric: str | None = None) -> str:
    normalized = _normalize_metric(metric)
    if normalized is not None:
        return f"predict_{normalized}_for_{task}"
    if "superni" in run_name.lower() or "sni" in run_name.lower():
        return f"predict_eval_rougeL_for_{task}"
    return f"predict_exact_match_for_{task}"


def _ready_record(run_name: str, metric: str, cl_scores: dict) -> dict:
    return {
        "run_name": run_name,
        "metric": metric,
        "AP": float(cl_scores["Cl"]),
        "FT": float(cl_scores["Fgt"]),
        "Fwt": float(cl_scores["Fwt"]),
        "BWT": float(cl_scores["Bwt"]),
    }


def _parse_args(argv: List[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    parser.add_argument("single_path", help="legacy positional argument (retained for compatibility)")
    parser.add_argument("base_dir", nargs="?", default=None)
    parser.add_argument(
        "--metric",
        default=None,
        help="explicit metric override: eval_rougeL/rougeL or exact_match",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()
    run_name = args.run_name
    try:
        metric_override = _normalize_metric(args.metric)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    base_dir = _find_base_dir(run_name, args.base_dir)
    metric_label = metric_override or "legacy run-name inference"
    print(f"[INFO] base_dir={base_dir}  run_name={run_name}  metric={metric_label}")

    order_file = os.path.join(base_dir, run_name, "outputs", "task_order.txt")
    if not os.path.exists(order_file):
        print(f"[ERROR] task_order.txt not found: {order_file}")
        sys.exit(1)
    with open(order_file) as f:
        data_list = f.read().strip().split(",")
    task_num = len(data_list)
    out_root = os.path.join(base_dir, run_name, "outputs")

    scores: List[List[float]] = []
    missing_files: List[str] = []
    missing_keys: List[str] = []
    for i in range(task_num):
        line = []
        res_file = os.path.join(out_root, f"{i+1}-{data_list[i]}", "all_results.json")
        result = json.load(open(res_file)) if os.path.exists(res_file) else {}
        if not result:
            print(f"[WARN] missing {res_file}")
            missing_files.append(res_file)
        for j in range(i + 1):
            key = _metric_key(run_name, data_list[j], metric_override)
            if key not in result:
                missing_keys.append(f"{res_file}:{key}")
            line.append(result.get(key, 0.0))
        line.extend([0.0] * (task_num - i - 1))
        scores.append(line)

    cl_scores = cal_continue_learning_metrics(scores)
    print(json.dumps(cl_scores, indent=2))
    avg_scores = [sum(line[: i + 1]) / (i + 1) for i, line in enumerate(scores)]
    print("avg_scores:", avg_scores)

    # was the bare relative "results" dir, which recreated the pre-refactor
    # <root>/results; scored runs now live in <root>/outputs/results.
    results_dir = os.environ.get("SIGROUTE_RESULTS_DIR") or os.path.join(
        _repo_root(), "outputs", "results"
    )
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, run_name + ".txt")
    with open(results_path, "w") as f:
        f.write(json.dumps(cl_scores, indent=2) + "\n")
        for i, line in enumerate(scores):
            f.write(f"{i}: " + " ".join(f"{v:.2f}" for v in line) + "\n")
    print(f"[INFO] {results_path} written")
    resolved_metric = metric_override or (
        "eval_rougeL" if "superni" in run_name.lower() or "sni" in run_name.lower()
        else "exact_match"
    )
    print("[score-ready] ===== READY-TO-COPY =====")
    print(json.dumps(_ready_record(run_name, resolved_metric, cl_scores), sort_keys=True))

    # A compact, stable artifact consumed by the shell runner's final stdout
    # block.  This is reporting-only: AP/FT are aliases for the existing
    # Cl/Fgt aggregation and no prediction or training behavior is changed.
    final_results = {
        "run_name": run_name,
        "task_count": task_num,
        "completed": not missing_files and not missing_keys,
        "AP": cl_scores["Cl"],
        "FT": cl_scores["Fgt"],
        "FWT": cl_scores["Fwt"],
        "BWT": cl_scores["Bwt"],
        "missing_files": len(missing_files),
        "missing_metric_keys": len(missing_keys),
    }
    final_path = os.path.join(base_dir, run_name, "final_results.json")
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)
    print(f"[INFO] {final_path} written")


if __name__ == "__main__":
    main()
