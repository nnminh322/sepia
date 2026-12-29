#!/usr/bin/env python3
"""Evaluate 4 T5-Large router variants x 2 orders on held-out test embeddings.

This is a CPU-only post-training probe.  It never extracts embeddings, trains a
router, or falls back to train.npz.  Run extract_embeddings_t5.py --splits test
once before invoking this script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sigroute.embeddings.loader import _load_embeddings, routing_report  # noqa: E402
from src.sigroute.router.router import TBDPENRouter  # noqa: E402
from src.sigroute.ablation.config import SUPERNI_ORDERS  # noqa: E402


VARIANT_RUN_NAMES = {
    "full_offline": "sigroute_router_full_offline_t5l_{order}_s42",
    "gaussian_score": "sigroute_router_gaussian_score_t5l_{order}_s42",
    "no_topology_witness": "sigroute_router_no_topology_witness_t5l_{order}_s42",
    "simple": "sigroute_router_simple_t5l_{order}_s42",
}


def _checkpoint_dir(artifact_dir: Path, run_name: str, tasks: list[str]) -> Path:
    return (
        artifact_dir
        / run_name
        / "outputs"
        / f"{len(tasks)}-{tasks[-1]}"
        / "saved_weights"
    )


def _require_payload(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    with path.open("rb") as stream:
        first_line = stream.readline(256)
    if first_line.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(
            f"{label} is only a Git LFS pointer, not the real payload: {path}. "
            "Fetch/copy the artifact first."
        )


def _validate_router_tasks(router: TBDPENRouter, tasks: list[str], router_dir: Path) -> None:
    actual = [str(task) for task in router.signatures]
    if actual != tasks:
        raise RuntimeError(
            f"Router/task order mismatch in {router_dir}: "
            f"router={actual}, expected={tasks}"
        )


def _score_one(
    *,
    variant: str,
    order: str,
    artifact_dir: Path,
    embedding_dir: Path,
    out_dir: Path,
    device: str,
    expected_total: int,
) -> dict:
    tasks = list(SUPERNI_ORDERS[order])
    run_name = VARIANT_RUN_NAMES[variant].format(order=order)
    router_dir = _checkpoint_dir(artifact_dir, run_name, tasks)
    stats_path = router_dir / "tbdpen_stats.npz"
    energy_path = router_dir / "tbdpen_energy.pt"
    _require_payload(stats_path, f"{variant}/{order} router statistics")
    _require_payload(energy_path, f"{variant}/{order} router residual weights")

    embeddings = _load_embeddings(str(embedding_dir), tasks, "test")
    dimension = int(next(iter(embeddings.values())).shape[1])
    router = TBDPENRouter(
        d=dimension,
        device=device,
        deterministic_inference=True,
    )
    router.load(str(router_dir))
    if not router.signatures:
        raise RuntimeError(f"Loaded zero router signatures from {router_dir}")
    _validate_router_tasks(router, tasks, router_dir)

    report = routing_report(router, embeddings, tasks)
    if expected_total > 0 and report["n_total"] != expected_total:
        raise RuntimeError(
            f"Unexpected held-out sample count for {order}: {report['n_total']} != "
            f"{expected_total}. Check that these are the complete SuperNI test caches."
        )
    report.update(
        {
            "variant": variant,
            "order": order,
            "embedding_split": "test",
            "embedding_dir": str(embedding_dir.resolve()),
            "router_dir": str(router_dir.resolve()),
            "macro_routing_acc": float(
                np.mean([result["acc"] for result in report["per_task"].values()])
            ),
            "deterministic_inference": True,
        }
    )
    output_path = out_dir / f"{variant}_o{order[-1]}.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[routing-test] {variant:21s} {order}: "
        f"micro={100.0 * report['overall_routing_acc']:.2f}% "
        f"macro={100.0 * report['macro_routing_acc']:.2f}% "
        f"errors={report['misroute_total']}/{report['n_total']}"
    )
    return report


def _write_summary(reports: list[dict], out_dir: Path) -> Path:
    full = {
        report["order"]: report
        for report in reports
        if report["variant"] == "full_offline"
    }
    lines = [
        "Held-out routing accuracy — T5-Large SuperNI ablation routers",
        "Split: TEST only (strict; no train fallback). Inference: deterministic.",
        "",
        f"{'variant':23s} {'order':>5s} {'micro%':>8s} {'macro%':>8s} "
        f"{'delta_micro_pp':>14s} {'errors':>8s} {'n':>8s}",
    ]
    for report in reports:
        reference = full[report["order"]]["overall_routing_acc"]
        delta_pp = 100.0 * (report["overall_routing_acc"] - reference)
        order_label = f"O{report['order'][-1]}"
        lines.append(
            f"{report['variant']:23s} {order_label:>5s} "
            f"{100.0 * report['overall_routing_acc']:8.2f} "
            f"{100.0 * report['macro_routing_acc']:8.2f} "
            f"{delta_pp:14.2f} {report['misroute_total']:8d} {report['n_total']:8d}"
        )
    lines.extend(
        [
            "",
            "Interpretation: this is a held-out router-generalization diagnostic only.",
            "It cannot be converted into AP/FT; AP/FT require generation with the expert bank.",
        ]
    )
    path = out_dir / "SUMMARY_TEST.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact-dir", type=Path, default=ROOT / "ablation_t5_large")
    ap.add_argument(
        "--embedding-dir",
        type=Path,
        default=None,
        help="defaults to <artifact-dir>/embeddings_t5/t5-large/SuperNI",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "ablation_routing_test")
    ap.add_argument("--device", default="cpu", help="router probe device; CPU is sufficient")
    ap.add_argument(
        "--expected-total",
        type=int,
        default=1197,
        help="expected total test instances across the 15 checked-in tasks; 0 disables the check",
    )
    return ap


def main() -> None:
    args = parser().parse_args()
    artifact_dir = args.artifact_dir.resolve()
    embedding_dir = (
        args.embedding_dir.resolve()
        if args.embedding_dir is not None
        # was artifact_dir/"data/embeddings_t5": the repo-level embeddings_t5 -> data/embeddings_t5
        # move was wrongly applied here too, but the artifact bundle has no data/ level -- its
        # writer (scripts/extract_t5_ablation_test_embeddings.sh) writes <artifact-dir>/embeddings_t5.
        else artifact_dir / "embeddings_t5" / "t5-large" / "SuperNI"
    )
    if not artifact_dir.is_dir():
        raise SystemExit(f"Artifact directory does not exist: {artifact_dir}")
    if not embedding_dir.is_dir():
        raise SystemExit(f"Embedding directory does not exist: {embedding_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for order in ("superni_order1", "superni_order2"):
        for variant in VARIANT_RUN_NAMES:
            reports.append(
                _score_one(
                    variant=variant,
                    order=order,
                    artifact_dir=artifact_dir,
                    embedding_dir=embedding_dir,
                    out_dir=args.out_dir,
                    device=args.device,
                    expected_total=args.expected_total,
                )
            )
    summary_path = _write_summary(reports, args.out_dir)
    print(f"[routing-test] wrote {summary_path}")


if __name__ == "__main__":
    main()
