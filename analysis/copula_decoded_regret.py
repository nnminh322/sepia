#!/usr/bin/env python3
"""Split Statistical-K5 -> copula route flips by decoded exact-match regret.

This is a frozen-bank analysis.  It reads routing score caches and strict
prediction-pair caches; it never trains or generates.  Missing prediction
pairs are reported and cause a hard failure rather than being imputed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.sigroute.evaluation.metrics_text import exact_match_score  # noqa: E402
from src.sigroute.ablation.predict_ap import PredCache, load_final_predictions  # noqa: E402
from src.sigroute.ablation.config import ORDERS, normalize_order  # noqa: E402


def _load_scores(
    path: Path,
    tasks: List[str],
    key_template: str,
) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    result = {}
    with np.load(path, allow_pickle=False) as payload:
        for task in tasks:
            key = key_template.format(task=task)
            if key not in payload.files:
                raise KeyError(f"{path} is missing {key!r}")
            value = np.asarray(payload[key], dtype=np.float64)
            if value.ndim != 2 or value.shape[1] != len(tasks):
                raise ValueError(
                    f"{path}:{key} has shape {value.shape}; "
                    f"expected (N, {len(tasks)})"
                )
            if not np.isfinite(value).all():
                raise ValueError(f"{path}:{key} contains non-finite scores")
            result[task] = value
    return result


def _required_pairs(
    tasks: List[str],
    baseline: Dict[str, np.ndarray],
    candidate: Dict[str, np.ndarray],
) -> List[Tuple[str, int]]:
    pairs = set()
    for task in tasks:
        base = np.argmax(baseline[task], axis=1)
        new = np.argmax(candidate[task], axis=1)
        changed = np.flatnonzero(base != new)
        pairs.update((task, int(expert)) for expert in np.unique(base[changed]))
        pairs.update((task, int(expert)) for expert in np.unique(new[changed]))
    return sorted(pairs)


def _direction(expert: int, owner: int) -> str:
    if expert > owner:
        return "old_to_new"
    if expert < owner:
        return "new_to_old"
    return "correct"


def run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    baseline_path = Path(args.baseline_score_cache).resolve()
    copula_path = Path(args.copula_score_cache).resolve()
    run_dir = Path(args.expert_run_dir).resolve()

    baseline = _load_scores(baseline_path, tasks, "test::{task}")
    candidate = _load_scores(
        copula_path, tasks, f"{args.variant}::test::{{task}}"
    )
    final = load_final_predictions(str(run_dir), tasks)
    refs = {
        task: [str(row["label"]) for row in final[task]]
        for task in tasks
    }
    expected = {task: len(values) for task, values in refs.items()}
    cache = PredCache(str(run_dir), expected)

    for task in tasks:
        n = baseline[task].shape[0]
        if candidate[task].shape[0] != n or expected[task] != n:
            raise ValueError(
                f"alignment failure for {task}: baseline={n}, "
                f"candidate={candidate[task].shape[0]}, refs={expected[task]}"
            )

    required = _required_pairs(tasks, baseline, candidate)
    missing = [
        (task, expert)
        for task, expert in required
        if cache.get(task, expert) is None
    ]
    if missing:
        print(f"[REGRET-PREFLIGHT] missing prediction pairs: {len(missing)}")
        for task, expert in missing:
            print(f"[REGRET-MISSING] {task} -> expert_{expert}")
        raise SystemExit(
            "Prediction cache is incomplete. Materialize both statistical_k5 "
            f"and {args.variant} pairs, rerun the router report, then retry."
        )
    print(
        f"[REGRET-PREFLIGHT] verified {len(required)} changed-route "
        "prediction pairs"
    )

    totals: Counter = Counter()
    per_task = {}
    for owner, task in enumerate(tasks):
        base_route = np.argmax(baseline[task], axis=1)
        new_route = np.argmax(candidate[task], axis=1)
        changed = np.flatnonzero(base_route != new_route)
        counts: Counter = Counter()

        for index in changed.tolist():
            before = int(base_route[index])
            after = int(new_route[index])
            base_pred = cache.get(task, before)
            new_pred = cache.get(task, after)
            assert base_pred is not None and new_pred is not None
            truth = refs[task][index]
            base_hit = bool(exact_match_score(base_pred[index], truth))
            new_hit = bool(exact_match_score(new_pred[index], truth))

            counts["route_changes"] += 1
            if before != owner and after == owner:
                counts["route_corrected"] += 1
            elif before == owner and after != owner:
                counts["route_regressed"] += 1
            else:
                counts["wrong_to_wrong"] += 1

            counts[f"baseline_{_direction(before, owner)}"] += 1
            counts[f"candidate_{_direction(after, owner)}"] += 1

            if not base_hit and new_hit:
                counts["decoded_gain"] += 1
            elif base_hit and not new_hit:
                counts["decoded_loss"] += 1
            elif base_hit:
                counts["same_correct"] += 1
            else:
                counts["same_wrong"] += 1

        counts["zero_decoded_regret"] = (
            counts["same_correct"] + counts["same_wrong"]
        )
        counts["net_decoded_em_hits"] = (
            counts["decoded_gain"] - counts["decoded_loss"]
        )
        row = dict(counts)
        row["n"] = expected[task]
        per_task[task] = row
        totals.update(counts)

    report = {
        "protocol": "final-route-decoded-exact-match-regret-v1",
        "order": order,
        "variant": args.variant,
        "tasks": tasks,
        "totals": dict(totals),
        "per_task": per_task,
        "inputs": {
            "baseline_score_cache": str(baseline_path),
            "copula_score_cache": str(copula_path),
            "expert_run_dir": str(run_dir),
        },
        "scope_note": (
            "Decoded regret is exact-match outcome change on final-round route "
            "flips only; it is not a loss-gap estimate or the full AP/FT matrix."
        ),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    keys = (
        "route_changes", "route_corrected", "route_regressed", "wrong_to_wrong",
        "decoded_gain", "decoded_loss", "zero_decoded_regret",
        "same_correct", "same_wrong", "net_decoded_em_hits",
    )
    print("[REGRET-READY] ===== COPY TABLE =====")
    print(
        "[REGRET-RESULT] "
        + " ".join(f"{key}={totals[key]}" for key in keys)
    )
    print(f"[REGRET-READY] wrote {output}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--order", required=True)
    result.add_argument("--baseline-score-cache", required=True)
    result.add_argument("--copula-score-cache", required=True)
    result.add_argument("--expert-run-dir", required=True)
    result.add_argument("--variant", default="copula_fixed_r8")
    result.add_argument("--output", required=True)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
