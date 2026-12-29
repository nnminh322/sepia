#!/usr/bin/env python3
"""Select a copula rank on dev routing, then reveal only its test result.

Rank zero is the factorized Statistical-K5 reference.  It is included in the
candidate set so the protocol can honestly decide that dependence correction
does not help.  Ties are resolved toward the smaller rank.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.sigroute.ablation.config import ORDERS, normalize_order  # noqa: E402


def _parse_ranks(raw: str) -> List[int]:
    ranks = sorted({int(value.strip()) for value in raw.split(",") if value.strip()})
    if not ranks or any(rank <= 0 for rank in ranks):
        raise argparse.ArgumentTypeError("--ranks must contain positive integers")
    return ranks


def _load_scores(
    path: Path,
    tasks: List[str],
    split: str,
    rank: int,
) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    result: Dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as payload:
        for task in tasks:
            key = f"{split}::{task}" if rank == 0 else f"r{rank}::{split}::{task}"
            if key not in payload.files:
                raise KeyError(f"{path} is missing {key!r}")
            scores = np.asarray(payload[key], dtype=np.float64)
            if scores.ndim != 2 or scores.shape[1] != len(tasks):
                raise ValueError(
                    f"{path}:{key} has shape {scores.shape}; "
                    f"expected (N, {len(tasks)})"
                )
            if not np.isfinite(scores).all():
                raise ValueError(f"{path}:{key} contains non-finite scores")
            result[task] = scores
    return result


def _routing_metrics(tasks: List[str], scores: Dict[str, np.ndarray]) -> dict:
    total = 0
    correct = 0
    per_task = {}
    old_to_new = 0
    new_to_old = 0
    for owner, task in enumerate(tasks):
        decisions = np.argmax(scores[task], axis=1)
        n = int(decisions.size)
        hits = int(np.sum(decisions == owner))
        total += n
        correct += hits
        old_to_new += int(np.sum(decisions > owner))
        new_to_old += int(np.sum(decisions < owner))
        per_task[task] = {
            "n": n,
            "correct": hits,
            "errors": n - hits,
            "accuracy": 100.0 * hits / n if n else 0.0,
        }
    macro = float(np.mean([row["accuracy"] for row in per_task.values()]))
    return {
        "routing": 100.0 * correct / total if total else 0.0,
        "macro": macro,
        "errors": total - correct,
        "total": total,
        "old_to_new": old_to_new,
        "new_to_old": new_to_old,
        "per_task": per_task,
    }


def _compact(rank: int, metrics: dict) -> dict:
    return {
        "rank": rank,
        **{key: metrics[key] for key in (
            "routing", "macro", "errors", "total", "old_to_new", "new_to_old"
        )},
    }


def _print_row(prefix: str, row: dict) -> None:
    print(
        f"[RANK-{prefix}] rank={row['rank']} "
        f"routing={row['routing']:.4f}% macro={row['macro']:.4f}% "
        f"errors={row['errors']}/{row['total']} "
        f"old->new={row['old_to_new']} new->old={row['new_to_old']}"
    )


def run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    baseline = Path(args.baseline_score_cache).resolve()
    sweep = Path(args.rank_score_cache).resolve()
    candidates = [0, *args.ranks]

    dev_rows = []
    for rank in candidates:
        source = baseline if rank == 0 else sweep
        metrics = _routing_metrics(tasks, _load_scores(source, tasks, "dev", rank))
        dev_rows.append(_compact(rank, metrics))
        _print_row("DEV", dev_rows[-1])

    selected = min(dev_rows, key=lambda row: (row["errors"], row["rank"]))
    rank = int(selected["rank"])
    source = baseline if rank == 0 else sweep
    test_metrics = _routing_metrics(tasks, _load_scores(source, tasks, "test", rank))
    test_row = _compact(rank, test_metrics)

    print(
        f"[RANK-SELECT] criterion=dev_errors tie_break=smaller_rank "
        f"selected_rank={rank}"
    )
    _print_row("TEST", test_row)

    report = {
        "protocol": "dev-routing-selection-v1",
        "order": order,
        "tasks": tasks,
        "candidate_ranks": candidates,
        "selection_split": "dev",
        "selection_criterion": "minimum routing errors; ties choose smaller rank",
        "dev": dev_rows,
        "selected_rank": rank,
        "selected_test": {**test_row, "per_task": test_metrics["per_task"]},
        "inputs": {
            "baseline_score_cache": str(baseline),
            "rank_score_cache": str(sweep),
        },
        "interpretation_note": (
            "If test results for several ranks were inspected before this run, "
            "treat this as a retrospective protocol audit, not confirmation."
        ),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[RANK-READY] wrote {output}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--order", required=True)
    result.add_argument("--baseline-score-cache", required=True)
    result.add_argument("--rank-score-cache", required=True)
    result.add_argument("--ranks", type=_parse_ranks, default=_parse_ranks("2,4,8,16"))
    result.add_argument("--output", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
