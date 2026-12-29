#!/usr/bin/env python3
"""Aggregate the crossed T5 ablation runs into one AP/FT table."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sigroute.evaluation.metrics_cl import cal_continue_learning_metrics  # noqa: E402
from src.sigroute.evaluation.prediction_cache import (  # noqa: E402
    checkpoint_identity,
    router_checkpoint_identity,
)
from src.sigroute.ablation.config import (  # noqa: E402
    ABLATION_ROWS,
    EXPERT_RUN_KEY,
    ROUTER_RUN_KEY,
    SUPERNI_ORDERS,
    normalize_order,
    planned_run_names,
)


ROW_LABELS = {
    "full": "Full",
    "no_c1": "-C1 router",
    "no_c2": "-C2 expert loss",
    "no_c1_no_c2": "-C1 -C2",
    "gaussian": "Gaussian score",
    "no_topology": "-Topology/witness",
    "no_rarity": "-Rarity",
    "no_boundary": "-Boundary expert signal",
}

_EXPERT_ID_CACHE: dict[str, dict] = {}
_ROUTER_ID_CACHE: dict[str, dict] = {}


def _cached_expert_identity(path: str) -> dict:
    key = str(Path(path).expanduser().resolve())
    if key not in _EXPERT_ID_CACHE:
        _EXPERT_ID_CACHE[key] = checkpoint_identity(key)
    return _EXPERT_ID_CACHE[key]


def _cached_router_identity(path: str) -> dict:
    key = str(Path(path).expanduser().resolve())
    if key not in _ROUTER_ID_CACHE:
        _ROUTER_ID_CACHE[key] = router_checkpoint_identity(key)
    return _ROUTER_ID_CACHE[key]


def _validate_provenance(
    base_dir: Path,
    run_name: str,
    order: str,
    row_name: str,
    expert_run: str,
    router_run: str,
) -> None:
    tasks = list(SUPERNI_ORDERS[order])
    for round_idx, current_task in enumerate(tasks, 1):
        out = base_dir / run_name / "outputs" / f"{round_idx}-{current_task}"
        manifest_path = out / "evaluation_sources.json"
        if not manifest_path.is_file() or not (out / ".eval_done").is_file():
            raise FileNotFoundError(
                f"Strict ablation summary needs completed evaluation provenance: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            "ablation": row_name,
            "mode": "cross_eval",
            "task": current_task,
            "task_prefix": tasks[:round_idx],
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(
                    f"Provenance mismatch in {manifest_path}: {key}="
                    f"{manifest.get(key)!r}, expected {value!r}"
                )
        env = manifest.get("tbdpen_t5_env", {})
        if env.get("TBDPEN_T5_DIRECTED_RECLAIM") != "0":
            raise ValueError(f"DR must be off for local ablations: {manifest_path}")
        if env.get("TBDPEN_T5_DETERMINISTIC_ROUTE") != "1":
            raise ValueError(f"Deterministic router protocol missing: {manifest_path}")
        expert_paths = [
            *manifest.get("previous_lora_paths", []),
            manifest.get("current_lora_path"),
        ]
        if any(not path for path in expert_paths):
            raise ValueError(f"Incomplete expert source list: {manifest_path}")
        expected_expert_paths = [
            base_dir / expert_run / "outputs" / f"{idx}-{task}" / "saved_weights"
            for idx, task in enumerate(tasks[:round_idx], 1)
        ]
        if [str(Path(path).resolve()) for path in expert_paths] != [
            str(path.resolve()) for path in expected_expert_paths
        ]:
            raise ValueError(f"Wrong expert bank for row {row_name}: {manifest_path}")
        expected_cache = (base_dir / expert_run / "outputs" / "pred_cache").resolve()
        if Path(manifest.get("prediction_cache_dir", "")).resolve() != expected_cache:
            raise ValueError(f"Wrong prediction cache for row {row_name}: {manifest_path}")
        current_expert_ids = [_cached_expert_identity(path) for path in expert_paths]
        if manifest.get("expert_checkpoint_ids") != current_expert_ids:
            raise ValueError(f"Expert checkpoint changed after evaluation: {manifest_path}")
        router_path = manifest.get("router_path")
        expected_router_path = (
            base_dir / router_run / "outputs" / f"{round_idx}-{current_task}" / "saved_weights"
        )
        if not router_path or Path(router_path).resolve() != expected_router_path.resolve():
            raise ValueError(f"Wrong router bank for row {row_name}: {manifest_path}")
        if not router_path or manifest.get("router_checkpoint_id") != _cached_router_identity(router_path):
            raise ValueError(f"Router checkpoint changed after evaluation: {manifest_path}")


def _load_metrics(base_dir: Path, run_name: str, order: str) -> dict[str, float]:
    tasks = list(SUPERNI_ORDERS[order])
    scores: list[list[float]] = []
    for round_idx, current_task in enumerate(tasks, 1):
        result_path = base_dir / run_name / "outputs" / f"{round_idx}-{current_task}" / "all_results.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Missing ablation result: {result_path}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        row: list[float] = []
        for task in tasks[:round_idx]:
            key = f"predict_eval_rougeL_for_{task}"
            if key not in result:
                raise KeyError(f"Missing metric {key!r} in {result_path}")
            row.append(float(result[key]))
        row.extend([0.0] * (len(tasks) - round_idx))
        scores.append(row)
    raw = cal_continue_learning_metrics(scores)
    return {
        "AP": float(raw["Cl"]),
        "FT": float(raw["Fgt"]),
        "Fwt": float(raw["Fwt"]),
        "BWT": float(raw["Bwt"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--orders", default="superni_order1,superni_order2")
    ap.add_argument("--prefix", default="sigroute")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base-dir", type=Path, default=ROOT / "outputs/logs_and_outputs")
    ap.add_argument("--full-run-o1", default=None)
    ap.add_argument("--full-run-o2", default=None)
    # was ROOT/"results/..." (pre-refactor location); results now live under outputs/.
    ap.add_argument("--out-prefix", type=Path, default=ROOT / "outputs/results/t5_ablation_summary")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--strict-provenance",
        action="store_true",
        help="require every row/round to carry compatible strict evaluation manifests",
    )
    ap.add_argument(
        "--offline-full-router",
        action="store_true",
        help="expert-side rows used the independent Full router built from embeddings",
    )
    args = ap.parse_args()

    orders = [normalize_order(value) for value in args.orders.split(",") if value.strip()]
    run_map: dict[str, dict[str, str]] = {}
    source_map: dict[str, dict[str, tuple[str, str]]] = {}
    for order in orders:
        names = dict(planned_run_names(args.prefix, order, args.seed))
        override = args.full_run_o1 if order == "superni_order1" else args.full_run_o2
        if override:
            names["full"] = override
        run_map[order] = {
            "full": names["full"],
            **{row: names[f"eval_{row}"] for row in ABLATION_ROWS},
        }
        source_map[order] = {
            "full": (names["full"], names["full"]),
            **{
                row_name: (
                    names[EXPERT_RUN_KEY[row.expert_variant]],
                    (
                        names["router_full_offline"]
                        if args.offline_full_router and row.router_variant == "full"
                        else names[ROUTER_RUN_KEY[row.router_variant]]
                    ),
                )
                for row_name, row in ABLATION_ROWS.items()
            },
        }

    if args.dry_run:
        print(json.dumps({"orders": orders, "runs": run_map}, indent=2, ensure_ascii=False))
        return

    records: list[dict[str, object]] = []
    for row_name in ["full", *ABLATION_ROWS]:
        record: dict[str, object] = {"row": row_name, "method": ROW_LABELS[row_name]}
        for order in orders:
            if args.strict_provenance:
                _validate_provenance(
                    args.base_dir,
                    run_map[order][row_name],
                    order,
                    row_name,
                    *source_map[order][row_name],
                )
            metrics = _load_metrics(args.base_dir, run_map[order][row_name], order)
            short = "O1" if order == "superni_order1" else "O2"
            for metric, value in metrics.items():
                record[f"{short}_{metric}"] = value
        records.append(record)

    out_prefix = args.out_prefix
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    fields = ["row", "method"] + [
        f"{short}_{metric}"
        for short in ("O1", "O2")
        if any(f"{short}_{metric}" in record for record in records for metric in ("AP", "FT", "Fwt", "BWT"))
        for metric in ("AP", "FT", "Fwt", "BWT")
    ]
    # Preserve order while removing any repeated field generated by the compact comprehension.
    fields = list(dict.fromkeys(fields))
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    visible = [field for field in fields if field in {"method", "O1_AP", "O1_FT", "O2_AP", "O2_FT"}]
    lines = ["| " + " | ".join(visible) + " |", "|" + "|".join(["---"] + ["---:"] * (len(visible) - 1)) + "|"]
    for record in records:
        values = []
        for field in visible:
            value = record.get(field, "")
            values.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"[t5-ablation-summary] wrote {json_path}, {csv_path}, {md_path}")


if __name__ == "__main__":
    main()
