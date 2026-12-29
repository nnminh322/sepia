#!/usr/bin/env python3
"""Common-rank sensitivity for the Student-t copula router (routing only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from run_asa_routing_pilot import (
    ORDERS,
    _decisions_statistical,
    _load_all_embeddings,
    _load_and_validate_signatures,
    _load_or_build_score_cache,
    _routing_metrics,
    _signature_digest,
    normalize_order,
)
from run_copula_routing_pilot import (
    _component_raw_logpdf,
    _fit_factor,
    _heldout_nll,
    _logsumexp,
    _recover_training_rows,
    _student_latent,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "student_t_gaussian_copula_common_rank_sweep_v1"


def _ranks(value: str) -> list[int]:
    ranks = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not ranks or ranks[0] <= 0:
        raise ValueError("--ranks must contain positive integers")
    return ranks


def _fit_ranks(
    router: object,
    tasks: Sequence[str],
    recovered: dict[str, list[np.ndarray]],
    ranks: Sequence[int],
    eps: float,
) -> dict[int, dict[str, list[object]]]:
    fitted = {rank: {} for rank in ranks}
    for task_idx, task in enumerate(tasks, 1):
        for rank in ranks:
            fitted[rank][task] = []
        realized: dict[int, list[int]] = {rank: [] for rank in ranks}
        for component, rows in zip(router.signatures[task].components, recovered[task]):
            g = _student_latent(rows, component, eps)
            for rank in ranks:
                factor = _fit_factor(g, rank, max(ranks))
                fitted[rank][task].append(factor)
                realized[rank].append(factor.rank)
        print(
            f"[RANK-FIT] {task_idx:02d}/{len(tasks)} task={task} "
            + " ".join(f"r{rank}={realized[rank]}" for rank in ranks),
            flush=True,
        )
    return fitted


def _score_candidate(
    rows: np.ndarray,
    components: Sequence[object],
    factors: dict[int, list[object]],
    ranks: Sequence[int],
    eps: float,
    batch_size: int,
) -> dict[int, np.ndarray]:
    outputs: dict[int, list[np.ndarray]] = {rank: [] for rank in ranks}
    dimension = rows.shape[1]
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        component_scores: dict[int, list[np.ndarray]] = {rank: [] for rank in ranks}
        for component_idx, component in enumerate(components):
            raw = _component_raw_logpdf(batch, component)
            g = _student_latent(batch, component, eps)
            for rank in ranks:
                component_scores[rank].append(raw + factors[rank][component_idx].correction(g))
        for rank in ranks:
            matrix = np.stack(component_scores[rank], axis=1)
            outputs[rank].append((_logsumexp(matrix) / float(dimension)).astype(np.float32))
    return {rank: np.concatenate(outputs[rank]) for rank in ranks}


def _manifest(router: object, tasks: Sequence[str], emb_dir: Path, ranks: Sequence[int], eps: float) -> str:
    payload = {
        "protocol": PROTOCOL,
        "tasks": list(tasks),
        "embedding_dir": str(emb_dir.resolve()),
        "ranks": list(ranks),
        "pit_eps": eps,
        "signature_sha256": {task: _signature_digest(router.signatures[task]) for task in tasks},
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _load_or_score(
    args: argparse.Namespace,
    router: object,
    tasks: Sequence[str],
    dev: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    ranks: Sequence[int],
    factors: dict[int, dict[str, list[object]]],
) -> dict[int, dict[str, dict[str, np.ndarray]]]:
    manifest = _manifest(router, tasks, args.emb_dir, ranks, args.pit_eps)
    scores = {rank: {"dev": {}, "test": {}} for rank in ranks}
    if args.score_cache.is_file() and not args.rebuild_score_cache:
        with np.load(args.score_cache, allow_pickle=False) as data:
            if str(np.asarray(data["manifest_json"]).item()) != manifest:
                raise ValueError(f"Rank-sweep cache provenance mismatch: {args.score_cache}")
            for rank in ranks:
                for split, embeddings in (("dev", dev), ("test", test)):
                    for task in tasks:
                        value = np.asarray(data[f"r{rank}::{split}::{task}"], dtype=np.float32)
                        if value.shape != (len(embeddings[task]), len(tasks)):
                            raise ValueError(f"Stale score shape r{rank}/{split}/{task}: {value.shape}")
                        scores[rank][split][task] = value
        print(f"[RANK-CACHE] loaded {args.score_cache}", flush=True)
        return scores

    for split, embeddings in (("dev", dev), ("test", test)):
        for owner_idx, owner in enumerate(tasks, 1):
            matrices = {
                rank: np.empty((len(embeddings[owner]), len(tasks)), dtype=np.float32)
                for rank in ranks
            }
            for candidate_idx, candidate in enumerate(tasks):
                print(
                    f"[RANK-SCORE] split={split} owner={owner_idx:02d}/{len(tasks)}:{owner} "
                    f"candidate={candidate_idx + 1:02d}/{len(tasks)}:{candidate}",
                    flush=True,
                )
                candidate_scores = _score_candidate(
                    embeddings[owner],
                    router.signatures[candidate].components,
                    {rank: factors[rank][candidate] for rank in ranks},
                    ranks,
                    args.pit_eps,
                    args.batch_size,
                )
                for rank in ranks:
                    matrices[rank][:, candidate_idx] = candidate_scores[rank]
            for rank in ranks:
                scores[rank][split][owner] = matrices[rank]

    args.score_cache.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"manifest_json": np.asarray(manifest)}
    for rank in ranks:
        for split in ("dev", "test"):
            for task in tasks:
                payload[f"r{rank}::{split}::{task}"] = scores[rank][split][task]
    np.savez_compressed(args.score_cache, **payload)
    print(f"[RANK-CACHE] wrote {args.score_cache}", flush=True)
    return scores


def _verify_r8(reference: Path, tasks: Sequence[str], scores: dict[int, dict[str, dict[str, np.ndarray]]]) -> None:
    if 8 not in scores:
        return
    if not reference.is_file():
        raise FileNotFoundError(f"Requested r8 reference cache is missing: {reference}")
    maximum = 0.0
    with np.load(reference, allow_pickle=False) as data:
        for split in ("dev", "test"):
            for task in tasks:
                expected = np.asarray(data[f"copula_fixed_r8::{split}::{task}"], dtype=np.float32)
                maximum = max(maximum, float(np.max(np.abs(expected - scores[8][split][task]))))
    if maximum > 2e-5:
        raise RuntimeError(f"Rank-sweep r8 differs from pilot cache: max_abs={maximum:.3e}")
    print(f"[RANK-PREFLIGHT] r8 reproduces pilot cache: max_abs={maximum:.3e}", flush=True)


def run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    ranks = _ranks(args.ranks)
    dev, test, dimension = _load_all_embeddings(args.emb_dir, tasks)
    router = _load_and_validate_signatures(args.stat_router_run, tasks, dimension, args.device)
    baseline_cache = args.baseline_score_cache or (args.stat_router_run / f"asa_score_cache_{order}.npz")
    baseline_dev, baseline_test = _load_or_build_score_cache(
        baseline_cache, router, tasks, args.emb_dir, dev, test, args.device,
        args.batch_size, False,
    )
    recovered = _recover_training_rows(router, tasks, args.emb_dir)
    factors = _fit_ranks(router, tasks, recovered, ranks, args.pit_eps)
    scores = _load_or_score(args, router, tasks, dev, test, ranks, factors)
    if args.reference_copula_cache:
        _verify_r8(args.reference_copula_cache, tasks, scores)

    rows: list[dict[str, object]] = []
    baseline_routing = _routing_metrics(_decisions_statistical(tasks, baseline_test), tasks)
    baseline_nll = _heldout_nll(baseline_dev, tasks)
    print(
        f"[RANK-RESULT] rank=0 routing={100 * baseline_routing['micro_accuracy']:.4f}% "
        f"macro={100 * baseline_routing['macro_accuracy']:.4f}% errors={baseline_routing['errors']}/{baseline_routing['total']} "
        f"dev_nll_micro={baseline_nll[0]:.7f}",
        flush=True,
    )
    rows.append({"rank": 0, "routing": baseline_routing, "dev_nll_micro": baseline_nll[0], "dev_nll_macro": baseline_nll[1]})
    for rank in ranks:
        routing = _routing_metrics(_decisions_statistical(tasks, scores[rank]["test"]), tasks)
        nll = _heldout_nll(scores[rank]["dev"], tasks)
        print(
            f"[RANK-RESULT] rank={rank} routing={100 * routing['micro_accuracy']:.4f}% "
            f"macro={100 * routing['macro_accuracy']:.4f}% errors={routing['errors']}/{routing['total']} "
            f"dev_nll_micro={nll[0]:.7f}",
            flush=True,
        )
        rows.append({"rank": rank, "routing": routing, "dev_nll_micro": nll[0], "dev_nll_macro": nll[1]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"order": order, "ranks": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[RANK-READY] wrote {args.output}", flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order", required=True)
    ap.add_argument("--stat-router-run", type=Path, required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--ranks", default="2,4,8,16")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--pit-eps", type=float, default=1e-7)
    ap.add_argument("--baseline-score-cache", type=Path, default=None)
    ap.add_argument("--score-cache", type=Path, required=True)
    ap.add_argument("--reference-copula-cache", type=Path, default=None)
    ap.add_argument("--rebuild-score-cache", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
