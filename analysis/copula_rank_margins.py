#!/usr/bin/env python3
"""Owner-margin summary across copula ranks (0=baseline, rank sweep, MP).

Reuses the owner-margin definition from analyze_copula_routing._margin and the
score-cache loader from select_copula_rank_by_dev._load_scores.  For each rank
bucket in [0, *ranks, "MP"], loads per-task routing scores, computes the
owner margin (owner logit minus the best competing logit) per example,
concatenates across tasks, and reports the mean and a low percentile (the
left tail is where routing regressions live).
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

from copula_routing import _margin  # noqa: E402
from copula_select_rank import _load_scores, _parse_ranks  # noqa: E402
from src.sigroute.ablation.config import ORDERS, normalize_order  # noqa: E402


def _load_mp_scores(path: Path, tasks: List[str], split: str) -> Dict[str, np.ndarray]:
    """Load the MP copula scores; _load_scores does not know this key shape."""
    if not path.is_file():
        raise FileNotFoundError(path)
    result: Dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as payload:
        for task in tasks:
            key = f"copula_mp::{split}::{task}"
            if key not in payload.files:
                raise KeyError(f"{path} is missing {key!r}")
            scores = np.asarray(payload[key], dtype=np.float64)
            if scores.ndim != 2 or scores.shape[1] != len(tasks):
                raise ValueError(
                    f"{path}:{key} has shape {scores.shape}; expected (N, {len(tasks)})"
                )
            if not np.isfinite(scores).all():
                raise ValueError(f"{path}:{key} contains non-finite scores")
            result[task] = scores
    return result


def _bucket_margins(tasks: List[str], scores: Dict[str, np.ndarray]) -> np.ndarray:
    chunks = [_margin(scores[task], owner) for owner, task in enumerate(tasks)]
    return np.concatenate(chunks)


def run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    baseline_path = Path(args.baseline_score_cache).resolve()
    rank_path = Path(args.rank_score_cache).resolve()
    copula_path = Path(args.copula_score_cache).resolve()

    buckets: "list[object]" = [0, *args.ranks, "MP"]
    summary: Dict[str, Dict[str, float]] = {}
    for bucket in buckets:
        if bucket == "MP":
            scores = _load_mp_scores(copula_path, tasks, args.split)
        elif bucket == 0:
            scores = _load_scores(baseline_path, tasks, args.split, 0)
        else:
            scores = _load_scores(rank_path, tasks, args.split, int(bucket))
        margins = _bucket_margins(tasks, scores)
        key = str(bucket)
        summary[key] = {
            "mean": float(margins.mean()),
            f"p{args.percentile:g}": float(np.percentile(margins, args.percentile)),
            "n": int(margins.size),
        }
        row = summary[key]
        print(
            f"[RANK-MARGIN] rank={key} n={row['n']} mean={row['mean']:.7f} "
            f"p{args.percentile:g}={row[f'p{args.percentile:g}']:.7f}",
            flush=True,
        )

    report = {
        "order": order,
        "split": args.split,
        "ranks": args.ranks,
        "percentile": args.percentile,
        "buckets": summary,
        "inputs": {
            "baseline_score_cache": str(baseline_path),
            "rank_score_cache": str(rank_path),
            "copula_score_cache": str(copula_path),
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[RANK-MARGIN] wrote {output}", flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--baseline-score-cache", required=True)
    ap.add_argument("--rank-score-cache", required=True)
    ap.add_argument("--copula-score-cache", required=True)
    ap.add_argument("--ranks", type=_parse_ranks, default=_parse_ranks("2,4,8,16"))
    ap.add_argument("--percentile", type=float, default=5.0)
    ap.add_argument("--output", required=True)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
