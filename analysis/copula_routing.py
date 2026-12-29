#!/usr/bin/env python3
"""Paired error anatomy for K5, common-rank copula, and MP copula scores."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.sigroute.ablation.config import ORDERS, normalize_order  # noqa: E402


def _load(path: Path, keys: list[str]) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in keys if key not in data.files]
        if missing:
            raise KeyError(f"{path} lacks {missing[:4]}")
        return {key: np.asarray(data[key], dtype=np.float32) for key in keys}


def _margin(scores: np.ndarray, owner: int) -> np.ndarray:
    other = scores.copy()
    other[:, owner] = -np.inf
    return scores[:, owner] - np.max(other, axis=1)


def run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    base_keys = [f"test::{task}" for task in tasks]
    fixed_keys = [f"copula_fixed_r8::test::{task}" for task in tasks]
    mp_keys = [f"copula_mp::test::{task}" for task in tasks]
    base_raw = _load(args.baseline_score_cache, base_keys)
    copula_raw = _load(args.copula_score_cache, fixed_keys + mp_keys)

    totals = Counter()
    confusions: dict[str, Counter[tuple[str, str]]] = {
        "statistical_k5": Counter(), "copula_fixed_r8": Counter(), "copula_mp": Counter()
    }
    per_task: dict[str, dict[str, object]] = {}
    margin_summary: dict[str, list[np.ndarray]] = {
        "statistical_k5": [], "copula_fixed_r8": [], "copula_mp": []
    }
    for owner, task in enumerate(tasks):
        matrices = {
            "statistical_k5": base_raw[f"test::{task}"],
            "copula_fixed_r8": copula_raw[f"copula_fixed_r8::test::{task}"],
            "copula_mp": copula_raw[f"copula_mp::test::{task}"],
        }
        n = len(matrices["statistical_k5"])
        if any(value.shape != (n, len(tasks)) for value in matrices.values()):
            raise ValueError(f"Score-shape mismatch for {task}")
        pred = {name: value.argmax(axis=1) for name, value in matrices.items()}
        correct = {name: value == owner for name, value in pred.items()}
        corrected = int(np.sum(~correct["statistical_k5"] & correct["copula_fixed_r8"]))
        regressed = int(np.sum(correct["statistical_k5"] & ~correct["copula_fixed_r8"]))
        totals.update(corrected=corrected, regressed=regressed, examples=n)
        task_row: dict[str, object] = {
            "n": n,
            "k5_errors": int(np.sum(~correct["statistical_k5"])),
            "fixed_r8_errors": int(np.sum(~correct["copula_fixed_r8"])),
            "mp_errors": int(np.sum(~correct["copula_mp"])),
            "k5_to_r8_corrected": corrected,
            "k5_to_r8_regressed": regressed,
            "net_error_change": regressed - corrected,
        }
        per_task[task] = task_row
        for name, values in matrices.items():
            margin_summary[name].append(_margin(values, owner))
            wrong = np.flatnonzero(pred[name] != owner)
            for predicted_idx in pred[name][wrong]:
                confusions[name][(task, tasks[int(predicted_idx)])] += 1

    discordant = totals["corrected"] + totals["regressed"]
    pvalue = float(binomtest(min(totals["corrected"], totals["regressed"]), discordant, 0.5).pvalue) if discordant else 1.0
    margins: dict[str, object] = {}
    for name, chunks in margin_summary.items():
        values = np.concatenate(chunks)
        margins[name] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "q01": float(np.quantile(values, 0.01)),
            "q05": float(np.quantile(values, 0.05)),
            "positive_fraction": float(np.mean(values > 0.0)),
        }
    report = {
        "order": order,
        "paired_k5_vs_fixed_r8": {
            "corrected": totals["corrected"],
            "regressed": totals["regressed"],
            "net_error_reduction": totals["corrected"] - totals["regressed"],
            "mcnemar_exact_p": pvalue,
        },
        "per_task": per_task,
        "owner_margin": margins,
        "top_confusions": {
            name: [
                {"source": source, "predicted": predicted, "count": count}
                for (source, predicted), count in counter.most_common(args.top_confusions)
            ]
            for name, counter in confusions.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    paired = report["paired_k5_vs_fixed_r8"]
    print(
        f"[COPULA-ANATOMY] corrected={paired['corrected']} regressed={paired['regressed']} "
        f"net={paired['net_error_reduction']:+d} McNemar-p={paired['mcnemar_exact_p']:.3e}",
        flush=True,
    )
    print("[COPULA-ANATOMY] ===== PER-TASK COPY TABLE =====", flush=True)
    print("task n k5_err r8_err mp_err corrected regressed net", flush=True)
    for task in tasks:
        row = per_task[task]
        print(
            f"{task} {row['n']} {row['k5_errors']} {row['fixed_r8_errors']} {row['mp_errors']} "
            f"{row['k5_to_r8_corrected']} {row['k5_to_r8_regressed']} {row['net_error_change']:+d}",
            flush=True,
        )
    for name, values in margins.items():
        print(
            f"[COPULA-MARGIN] variant={name} mean={values['mean']:.7f} median={values['median']:.7f} "
            f"q05={values['q05']:.7f} positive={100.0 * values['positive_fraction']:.4f}%",
            flush=True,
        )
    print(f"[COPULA-ANATOMY] wrote {args.output}", flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order", required=True)
    ap.add_argument("--baseline-score-cache", type=Path, required=True)
    ap.add_argument("--copula-score-cache", type=Path, required=True)
    ap.add_argument("--top-confusions", type=int, default=15)
    ap.add_argument("--output", type=Path, required=True)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
