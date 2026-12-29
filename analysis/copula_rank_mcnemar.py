#!/usr/bin/env python3
"""McNemar significance test between two copula ranks, plus a per-task
routing-error table across rank 0 (factorized Statistical-K5 baseline) and a
set of table ranks.

Rank 0 scores come from the baseline score cache (K5 rank-0 reference);
non-zero ranks come from the copula rank-sweep cache.  This is a read-only
CPU analysis over already-materialised score caches -- it does not touch the
model or re-run routing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import binomtest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.sigroute.ablation.config import ORDERS, normalize_order  # noqa: E402
from copula_select_rank import _load_scores, _routing_metrics  # noqa: E402


def _parse_ranks(raw: str) -> List[int]:
    ranks = sorted({int(value.strip()) for value in raw.split(",") if value.strip()})
    if not ranks or any(rank <= 0 for rank in ranks):
        raise argparse.ArgumentTypeError("--table-ranks must contain positive integers")
    return ranks


def _scores_for_rank(
    rank: int,
    baseline: Path,
    sweep: Path,
    tasks: List[str],
    split: str,
) -> Dict[str, np.ndarray]:
    source = baseline if rank == 0 else sweep
    return _load_scores(source, tasks, split, rank)


def _mcnemar(
    tasks: List[str],
    scores_a: Dict[str, np.ndarray],
    scores_b: Dict[str, np.ndarray],
) -> dict:
    corrected = 0
    regressed = 0
    for owner, task in enumerate(tasks):
        decisions_a = np.argmax(scores_a[task], axis=1)
        decisions_b = np.argmax(scores_b[task], axis=1)
        a_wrong = decisions_a != owner
        a_right = decisions_a == owner
        b_wrong = decisions_b != owner
        b_right = decisions_b == owner
        corrected += int(np.sum(a_wrong & b_right))
        regressed += int(np.sum(a_right & b_wrong))
    n = corrected + regressed
    p_value = float(binomtest(min(corrected, regressed), n, 0.5).pvalue) if n else 1.0
    return {
        "corrected": corrected,
        "regressed": regressed,
        "net": corrected - regressed,
        "p_value": p_value,
    }


def run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    baseline = Path(args.baseline_score_cache).resolve()
    sweep = Path(args.rank_score_cache).resolve()
    split = args.split
    table_ranks = args.table_ranks

    ranks_needed = sorted({0, *table_ranks, args.mcnemar_a, args.mcnemar_b})

    scores_by_rank: Dict[int, Dict[str, np.ndarray]] = {}
    metrics_by_rank: Dict[int, dict] = {}
    for rank in ranks_needed:
        scores = _scores_for_rank(rank, baseline, sweep, tasks, split)
        scores_by_rank[rank] = scores
        metrics_by_rank[rank] = _routing_metrics(tasks, scores)

    header_ranks = [0, *table_ranks]
    header = "task".ljust(28) + "".join(f"errors@r{r}".rjust(14) for r in header_ranks)
    print(header)
    per_task_error_table: Dict[str, Dict[str, int]] = {}
    for task in tasks:
        row = task.ljust(28)
        per_task_error_table[task] = {}
        for rank in header_ranks:
            errors = metrics_by_rank[rank]["per_task"][task]["errors"]
            per_task_error_table[task][str(rank)] = errors
            row += str(errors).rjust(14)
        print(row)

    rank_a, rank_b = args.mcnemar_a, args.mcnemar_b
    mcnemar_result = _mcnemar(tasks, scores_by_rank[rank_a], scores_by_rank[rank_b])
    print(
        f"[MCNEMAR] rank_a={rank_a} rank_b={rank_b} "
        f"corrected={mcnemar_result['corrected']} "
        f"regressed={mcnemar_result['regressed']} net={mcnemar_result['net']} "
        f"p_value={mcnemar_result['p_value']:.6g}"
    )

    report = {
        "protocol": "copula-rank-mcnemar-v1",
        "order": order,
        "tasks": tasks,
        "split": split,
        "table_ranks": header_ranks,
        "per_task_error_table": per_task_error_table,
        "mcnemar": {
            "a": rank_a,
            "b": rank_b,
            **mcnemar_result,
        },
        "inputs": {
            "baseline_score_cache": str(baseline),
            "rank_score_cache": str(sweep),
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[MCNEMAR-READY] wrote {output}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--order", required=True)
    result.add_argument("--baseline-score-cache", required=True)
    result.add_argument("--rank-score-cache", required=True)
    result.add_argument("--table-ranks", type=_parse_ranks, default=_parse_ranks("2,4,8"))
    result.add_argument("--mcnemar-a", type=int, default=4)
    result.add_argument("--mcnemar-b", type=int, default=8)
    result.add_argument("--split", default="test")
    result.add_argument("--output", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
