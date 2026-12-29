#!/usr/bin/env python3
"""Print a copy-ready mean +/- sample standard deviation across run seeds.

The script consumes the compact JSON artifacts already produced by the T5 and
LLaMA runners.  It deliberately refuses incomplete runs so a missing task can
never be averaged as a zero by accident.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any


def _infer_seed(path: Path, record: dict[str, Any]) -> int | None:
    if record.get("seed") is not None:
        return int(record["seed"])
    matches = re.findall(r"(?:^|[_-])s(\d+)(?=[_/.-]|$)", str(path))
    return int(matches[-1]) if matches else None


def _normalize_record(path: Path, record: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Return (benchmark kind, paper metrics) for one result artifact."""
    if "AP" in record:
        values = {
            key: float(record[key])
            for key in ("AP", "FT", "FWT", "BWT")
            if key in record
        }
        kind = str(record.get("benchmark", "T5"))
    elif "OP" in record and "FT" in record:
        # SuperNI's LLaMA evaluator stores average performance under the
        # protocol-neutral name OP; expose it as AP in the paper summary.
        values = {
            "AP": float(record["OP"]),
            "FT": float(record["FT"]),
            "BWT": float(record["BWT"]),
        }
        kind = "SuperNI"
    elif "OP" in record and "BWT_paper" in record:
        values = {
            "OP": float(record["OP"]),
            "BWT": float(record["BWT"]),
            "BWT_paper": float(record["BWT_paper"]),
        }
        kind = "TRACE"
    else:
        raise ValueError(
            f"{path}: unrecognized result schema; expected AP/FT or OP/BWT fields"
        )
    if not values:
        raise ValueError(f"{path}: no numeric paper metrics found")
    return kind, values


def summarize(paths: list[Path], explicit_seeds: list[int] | None = None) -> dict[str, Any]:
    if not paths:
        raise ValueError("at least one result JSON is required")
    if explicit_seeds is not None and len(explicit_seeds) != len(paths):
        raise ValueError(
            f"--seeds supplied {len(explicit_seeds)} values for {len(paths)} result files"
        )

    rows: list[dict[str, Any]] = []
    kinds: list[str] = []
    metric_names: tuple[str, ...] | None = None
    for index, path in enumerate(paths):
        with path.open(encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("completed") is not True:
            raise ValueError(
                f"{path}: run is not marked completed=true; refusing to average it"
            )
        kind, values = _normalize_record(path, record)
        current_names = tuple(values)
        if metric_names is None:
            metric_names = current_names
        elif current_names != metric_names:
            raise ValueError(
                f"{path}: metric schema {current_names} does not match {metric_names}"
            )
        seed = (
            explicit_seeds[index]
            if explicit_seeds is not None
            else _infer_seed(path, record)
        )
        if seed is None:
            raise ValueError(
                f"{path}: cannot infer seed; add --seeds in the same order as the files"
            )
        rows.append({"path": str(path), "seed": seed, "values": values})
        kinds.append(kind)

    seeds = [int(row["seed"]) for row in rows]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seed values must be distinct, got {seeds}")

    assert metric_names is not None
    metrics: dict[str, dict[str, Any]] = {}
    for name in metric_names:
        values = [float(row["values"][name]) for row in rows]
        metrics[name] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": values,
        }
    return {
        "benchmark": kinds[0] if len(set(kinds)) == 1 else "+".join(sorted(set(kinds))),
        "n_seeds": len(rows),
        "seeds": seeds,
        "std_definition": "sample_std_ddof_1" if len(rows) > 1 else "zero_for_single_run",
        "metrics": metrics,
        "files": [str(path) for path in paths],
    }


def _parse_seeds(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    values = [piece.strip() for piece in raw.split(",") if piece.strip()]
    if not values:
        raise ValueError("--seeds cannot be empty")
    return [int(value) for value in values]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print mean +/- sample std from completed SEPIA result JSONs"
    )
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument(
        "--seeds",
        help="comma-separated seeds, in the same order as result files; normally inferred",
    )
    args = parser.parse_args()

    try:
        summary = summarize(args.results, _parse_seeds(args.seeds))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    print("===== SEED_AGGREGATE =====")
    print(
        f"benchmark={summary['benchmark']} n_seeds={summary['n_seeds']} "
        f"seeds={','.join(map(str, summary['seeds']))}"
    )
    for name, stats in summary["metrics"].items():
        print(f"{name}={stats['mean']:.6f} +/- {stats['std']:.6f}")
    print(
        "SEED_AGGREGATE_JSON="
        + json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    )
    print("===== END_SEED_AGGREGATE =====")


if __name__ == "__main__":
    main()
