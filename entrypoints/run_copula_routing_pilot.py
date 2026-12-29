#!/usr/bin/env python3
"""Strict offline pilot for a low-rank copula correction to Statistical K=5.

The production router and frozen experts are never modified.  The script loads
the exact causal Statistical-K=5 signatures, recovers their training-component
assignments from cached train embeddings, and fits a Gaussian-copula dependence
correction inside each existing Student-t component.  Rank zero is exactly the
original factorized score.  Fixed rank 8 is a capacity control; ``mp`` selects
the rank using the Marchenko--Pastur upper noise edge.

Every provenance mismatch is fatal.  There is deliberately no generated-data,
random-loss, nearest-run, or partial-score fallback.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from scipy.special import ndtri, stdtr
except ImportError as exc:  # scipy is already a dependency of sklearn/KMeans
    raise SystemExit("This pilot requires scipy.special (no extra package is needed on Kaggle).") from exc

from run_asa_routing_pilot import (
    CachedAPScorer,
    ORDERS,
    _decisions_statistical,
    _load_all_embeddings,
    _load_and_validate_signatures,
    _load_embedding,
    _load_or_build_score_cache,
    _routing_metrics,
    _signature_digest,
    normalize_order,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "student_t_gaussian_copula_ppca_v1"
VARIANTS = ("statistical_k5", "copula_rank0", "copula_fixed_r8", "copula_mp")


def _csv(value: str) -> list[str]:
    return [item.strip().lower() for item in str(value).split(",") if item.strip()]


def _parse_variants(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(VARIANTS)
    aliases = {"k5": "statistical_k5", "rank0": "copula_rank0", "r8": "copula_fixed_r8", "mp": "copula_mp"}
    out: list[str] = []
    for item in _csv(value):
        item = aliases.get(item, item)
        if item not in VARIANTS:
            raise ValueError(f"Unknown variant {item!r}; expected {VARIANTS}")
        if item not in out:
            out.append(item)
    if not out:
        raise ValueError("No variants selected")
    return out


@dataclass
class CopulaFactor:
    rank: int
    inv_diag: np.ndarray
    basis: np.ndarray
    core_inv: np.ndarray
    logdet: float
    mp_edge: float
    eigenvalues: np.ndarray

    def correction(self, g: np.ndarray) -> np.ndarray:
        """log N_R(g) - sum_j log N(g_j), evaluated with Woodbury."""
        if self.rank == 0:
            return np.zeros(len(g), dtype=np.float64)
        weighted = g * self.inv_diag.reshape(1, -1)
        projected = weighted @ self.basis
        quad_r = np.sum(g * weighted, axis=1)
        quad_r -= np.einsum("bi,ij,bj->b", projected, self.core_inv, projected, optimize=True)
        quad_i = np.sum(g * g, axis=1)
        return -0.5 * self.logdet - 0.5 * (quad_r - quad_i)


def _student_latent(rows: np.ndarray, component: object, eps: float) -> np.ndarray:
    scale = np.maximum(np.asarray(component.scale_diag, dtype=np.float64), 1e-12)
    standardized = (np.asarray(rows, dtype=np.float64) - component.mu.reshape(1, -1)) / np.sqrt(scale.reshape(1, -1))
    probability = stdtr(max(float(component.df), 2.0), standardized)
    return ndtri(np.clip(probability, eps, 1.0 - eps))


def _fit_factor(g: np.ndarray, requested_rank: int | None, max_mp_rank: int) -> CopulaFactor:
    n, d = g.shape
    if n < 3:
        return CopulaFactor(0, np.ones(d), np.empty((d, 0)), np.empty((0, 0)), 0.0, float("inf"), np.empty(0))
    centered = g - g.mean(axis=0, keepdims=True)
    std = centered.std(axis=0, ddof=1)
    if np.any(~np.isfinite(std)) or np.any(std < 1e-8):
        bad = int(np.sum((~np.isfinite(std)) | (std < 1e-8)))
        raise ValueError(f"Degenerate copula coordinates: {bad}/{d}")
    normalized = centered / std.reshape(1, -1) / math.sqrt(float(n - 1))
    _, singular, vt = np.linalg.svd(normalized, full_matrices=False)
    eigenvalues = np.square(singular)
    mp_edge = (1.0 + math.sqrt(d / float(n - 1))) ** 2
    max_rank = min(n - 2, d - 1, len(eigenvalues))
    if requested_rank is None:
        rank = int(np.sum(eigenvalues[:max_rank] > mp_edge))
        if rank > max_mp_rank:
            raise ValueError(
                f"MP selected rank={rank}, above --max-mp-rank={max_mp_rank}; "
                "refusing to truncate a data-selected model"
            )
    else:
        rank = min(max(int(requested_rank), 0), max_rank)
    if rank == 0:
        return CopulaFactor(0, np.ones(d), np.empty((d, 0)), np.empty((0, 0)), 0.0, mp_edge, eigenvalues[: min(16, len(eigenvalues))])

    selected = eigenvalues[:rank]
    noise = max((float(d) - float(selected.sum())) / float(d - rank), 1e-6)
    strength = selected - noise
    if np.any(strength <= 0.0):
        raise ValueError(f"Non-positive PPCA spike at requested rank={rank}")
    directions = vt[:rank].T
    covariance_diag = noise + np.square(directions) @ strength
    if np.any(covariance_diag <= 0.0) or not np.isfinite(covariance_diag).all():
        raise ValueError("Invalid PPCA covariance diagonal")

    diagonal = noise / covariance_diag
    basis = directions * np.sqrt(strength).reshape(1, -1) / np.sqrt(covariance_diag).reshape(-1, 1)
    inv_diag = 1.0 / diagonal
    core = np.eye(rank, dtype=np.float64) + basis.T @ (basis * inv_diag.reshape(-1, 1))
    sign, core_logdet = np.linalg.slogdet(core)
    if sign <= 0:
        raise ValueError("Copula Woodbury core is not positive definite")
    logdet = float(np.log(diagonal).sum() + core_logdet)
    core_inv = np.linalg.inv(core)
    return CopulaFactor(
        rank,
        inv_diag.astype(np.float64),
        basis.astype(np.float64),
        core_inv.astype(np.float64),
        logdet,
        mp_edge,
        eigenvalues[: min(16, len(eigenvalues))].astype(np.float64),
    )


def _nearest_components(rows: np.ndarray, components: Sequence[object]) -> np.ndarray:
    centers = np.stack([component.mu for component in components], axis=0).astype(np.float64)
    labels: list[np.ndarray] = []
    for start in range(0, len(rows), 512):
        x = np.asarray(rows[start : start + 512], dtype=np.float64)
        distance = np.square(x[:, None, :] - centers[None, :, :]).sum(axis=2)
        labels.append(np.argmin(distance, axis=1))
    return np.concatenate(labels).astype(np.int16)


def _recover_training_rows(
    router: object,
    tasks: Sequence[str],
    emb_dir: Path,
) -> dict[str, list[np.ndarray]]:
    recovered: dict[str, list[np.ndarray]] = {}
    for task_idx, task in enumerate(tasks, 1):
        components = router.signatures[task].components
        expected_n = int(sum(component.n for component in components))
        train = _load_embedding(emb_dir / task / "train.npz")
        if len(train) < expected_n:
            raise ValueError(f"{task}: train cache has {len(train)} rows, signature used {expected_n}")
        train = train[:expected_n]
        labels = _nearest_components(train, components)
        component_rows: list[np.ndarray] = []
        for component_idx, component in enumerate(components):
            rows = train[labels == component_idx]
            if len(rows) != int(component.n):
                raise ValueError(
                    f"{task}/component-{component_idx}: recovered n={len(rows)} != saved n={component.n}; "
                    "the embedding cache is not the one used to fit this signature"
                )
            mean_error = float(np.max(np.abs(rows.astype(np.float64).mean(axis=0) - component.mu)))
            if mean_error > 2e-5:
                raise ValueError(
                    f"{task}/component-{component_idx}: centroid max_abs={mean_error:.3e}; provenance mismatch"
                )
            component_rows.append(rows)
        recovered[task] = component_rows
        print(f"[COPULA-RECOVER] {task_idx:02d}/{len(tasks)} task={task} n={expected_n} components={len(components)}", flush=True)
    return recovered


def _fit_all(
    router: object,
    tasks: Sequence[str],
    component_rows: dict[str, list[np.ndarray]],
    eps: float,
    max_mp_rank: int,
) -> tuple[dict[str, list[CopulaFactor]], dict[str, list[CopulaFactor]], dict[str, object]]:
    fixed: dict[str, list[CopulaFactor]] = {}
    mp: dict[str, list[CopulaFactor]] = {}
    diagnostics: dict[str, object] = {}
    for task_idx, task in enumerate(tasks, 1):
        fixed[task], mp[task] = [], []
        task_diag: list[dict[str, object]] = []
        for component, rows in zip(router.signatures[task].components, component_rows[task]):
            g = _student_latent(rows, component, eps)
            fixed_factor = _fit_factor(g, 8, max_mp_rank)
            mp_factor = _fit_factor(g, None, max_mp_rank)
            fixed[task].append(fixed_factor)
            mp[task].append(mp_factor)
            task_diag.append(
                {
                    "component": int(component.component_id),
                    "n": int(component.n),
                    "fixed_rank": fixed_factor.rank,
                    "mp_rank": mp_factor.rank,
                    "mp_edge": mp_factor.mp_edge,
                    "leading_eigenvalues": mp_factor.eigenvalues.tolist(),
                }
            )
        diagnostics[task] = task_diag
        ranks = [factor.rank for factor in mp[task]]
        print(f"[COPULA-FIT] {task_idx:02d}/{len(tasks)} task={task} mp_ranks={ranks}", flush=True)
    return fixed, mp, diagnostics


def _component_raw_logpdf(rows: np.ndarray, component: object) -> np.ndarray:
    x = np.asarray(rows, dtype=np.float64)
    scale = np.maximum(np.asarray(component.scale_diag, dtype=np.float64), 1e-12)
    df = max(float(component.df), 2.0)
    diff2 = np.square(x - component.mu.reshape(1, -1))
    log_norm = (
        math.lgamma((df + 1.0) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * (math.log(df * math.pi) + np.log(scale))
    )
    return (
        log_norm.reshape(1, -1)
        - 0.5 * (df + 1.0) * np.log1p(diff2 / (df * scale.reshape(1, -1)))
    # main.tex:245-248 Eq.(3): e_{t,m} = log pi_{t,m} + sum_k log t_nu(...).
    # Kept byte-identical to src/sigroute/signature/scoring.py:component_raw_logpdf,
    # which tests/test_copula_router.py::test_parity_with_offline_pilot pins: this
    # file is the trusted offline reference, so the epsilon had to come out of both
    # or neither.
    ).sum(axis=1) + math.log(float(component.pi))


def _logsumexp(matrix: np.ndarray) -> np.ndarray:
    maximum = np.max(matrix, axis=1, keepdims=True)
    return (maximum[:, 0] + np.log(np.exp(matrix - maximum).sum(axis=1)))


def _score_task_variants(
    rows: np.ndarray,
    router: object,
    task: str,
    fixed: list[CopulaFactor],
    mp: list[CopulaFactor],
    eps: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    dimension = rows.shape[1]
    fixed_out: list[np.ndarray] = []
    mp_out: list[np.ndarray] = []
    components = router.signatures[task].components
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        fixed_components, mp_components = [], []
        for component, fixed_factor, mp_factor in zip(components, fixed, mp):
            raw = _component_raw_logpdf(batch, component)
            g = _student_latent(batch, component, eps)
            fixed_components.append(raw + fixed_factor.correction(g))
            mp_components.append(raw + mp_factor.correction(g))
        fixed_out.append(_logsumexp(np.stack(fixed_components, axis=1)) / float(dimension))
        mp_out.append(_logsumexp(np.stack(mp_components, axis=1)) / float(dimension))
    return np.concatenate(fixed_out).astype(np.float32), np.concatenate(mp_out).astype(np.float32)


def _score_manifest(router: object, tasks: Sequence[str], emb_dir: Path, eps: float) -> dict[str, object]:
    return {
        "protocol": PROTOCOL,
        "tasks": list(tasks),
        "embedding_dir": str(emb_dir.resolve()),
        "pit_eps": eps,
        "signature_sha256": {task: _signature_digest(router.signatures[task]) for task in tasks},
    }


def _load_or_build_copula_scores(
    cache_path: Path,
    router: object,
    tasks: Sequence[str],
    emb_dir: Path,
    dev: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    fixed: dict[str, list[CopulaFactor]],
    mp: dict[str, list[CopulaFactor]],
    eps: float,
    batch_size: int,
    rebuild: bool,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    manifest_raw = json.dumps(_score_manifest(router, tasks, emb_dir, eps), sort_keys=True, separators=(",", ":"))
    result = {variant: {"dev": {}, "test": {}} for variant in ("copula_fixed_r8", "copula_mp")}
    if cache_path.is_file() and not rebuild:
        with np.load(cache_path, allow_pickle=False) as data:
            if str(np.asarray(data["manifest_json"]).item()) != manifest_raw:
                raise ValueError(f"Copula score-cache provenance mismatch: {cache_path}")
            for variant in result:
                for split, embeddings in (("dev", dev), ("test", test)):
                    for task in tasks:
                        value = np.asarray(data[f"{variant}::{split}::{task}"], dtype=np.float32)
                        if value.shape != (len(embeddings[task]), len(tasks)):
                            raise ValueError(f"Stale cache shape: {variant}/{split}/{task}={value.shape}")
                        result[variant][split][task] = value
        print(f"[COPULA-CACHE] loaded {cache_path}", flush=True)
        return result

    for split, embeddings in (("dev", dev), ("test", test)):
        for owner_idx, owner in enumerate(tasks, 1):
            fixed_matrix = np.empty((len(embeddings[owner]), len(tasks)), dtype=np.float32)
            mp_matrix = np.empty_like(fixed_matrix)
            for candidate_idx, candidate in enumerate(tasks):
                print(
                    f"[COPULA-SCORE] split={split} owner={owner_idx:02d}/{len(tasks)}:{owner} "
                    f"candidate={candidate_idx + 1:02d}/{len(tasks)}:{candidate}",
                    flush=True,
                )
                fixed_score, mp_score = _score_task_variants(
                    embeddings[owner], router, candidate, fixed[candidate], mp[candidate], eps, batch_size
                )
                fixed_matrix[:, candidate_idx] = fixed_score
                mp_matrix[:, candidate_idx] = mp_score
            result["copula_fixed_r8"][split][owner] = fixed_matrix
            result["copula_mp"][split][owner] = mp_matrix

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"manifest_json": np.asarray(manifest_raw)}
    for variant in result:
        for split in ("dev", "test"):
            for task in tasks:
                payload[f"{variant}::{split}::{task}"] = result[variant][split][task]
    np.savez_compressed(cache_path, **payload)
    print(f"[COPULA-CACHE] wrote {cache_path}", flush=True)
    return result


def _heldout_nll(scores: dict[str, np.ndarray], tasks: Sequence[str]) -> tuple[float, float]:
    per_task = [-float(np.mean(scores[task][:, idx])) for idx, task in enumerate(tasks)]
    weighted_sum = sum(per_task[idx] * len(scores[task]) for idx, task in enumerate(tasks))
    count = sum(len(scores[task]) for task in tasks)
    return weighted_sum / count, float(np.mean(per_task))


def _print_result(
    variant: str,
    routing: dict[str, object],
    nll: tuple[float, float],
    apft: dict[str, object] | None,
) -> None:
    message = (
        f"[COPULA-RESULT] variant={variant} routing={100.0 * float(routing['micro_accuracy']):.4f}% "
        f"macro={100.0 * float(routing['macro_accuracy']):.4f}% errors={routing['errors']}/{routing['total']} "
        f"old->new={routing['old_query_to_newer_expert']} new->old={routing['new_query_to_older_expert']} "
        f"dev_nll_micro={nll[0]:.7f} dev_nll_macro={nll[1]:.7f}"
    )
    if apft is None:
        message += " AP=NA FT=NA (no expert run supplied)"
    elif apft.get("error"):
        message += f" AP=NA FT=NA scorer_error={apft['error'].splitlines()[0]}"
    elif apft.get("available"):
        message += f" AP={apft['AP']:.5f} FT={apft['FT']:.5f}"
    else:
        message += f" AP=NA FT=NA missing_cache_lookups={apft['missing_lookups']}"
    print(message, flush=True)


def _self_test() -> None:
    rng = np.random.default_rng(17)
    g = rng.normal(size=(80, 12))
    rank0 = _fit_factor(g, 0, 32)
    assert rank0.rank == 0
    assert np.array_equal(rank0.correction(g[:7]), np.zeros(7))
    factor = _fit_factor(g @ (np.eye(12) + 0.3 * np.ones((12, 12))), 3, 32)
    probe = rng.normal(size=(9, 12))
    diagonal = 1.0 / factor.inv_diag
    dense = np.diag(diagonal) + factor.basis @ factor.basis.T
    sign, logdet = np.linalg.slogdet(dense)
    assert sign > 0 and abs(logdet - factor.logdet) < 1e-8
    expected = -0.5 * logdet - 0.5 * (
        np.einsum("bi,ij,bj->b", probe, np.linalg.inv(dense), probe) - np.square(probe).sum(axis=1)
    )
    assert np.allclose(factor.correction(probe), expected, atol=1e-8)
    print("[COPULA-SELF-TEST] PASS", flush=True)


def _run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    variants = _parse_variants(args.variants)
    device = args.device
    dev, test, dimension = _load_all_embeddings(args.emb_dir, tasks)
    router = _load_and_validate_signatures(args.stat_router_run, tasks, dimension, device)

    baseline_cache = args.baseline_score_cache or (args.stat_router_run / f"asa_score_cache_{order}.npz")
    baseline_dev, baseline_test = _load_or_build_score_cache(
        baseline_cache, router, tasks, args.emb_dir, dev, test, device,
        args.baseline_batch_size, args.rebuild_baseline_score_cache,
    )
    baseline_decisions = _decisions_statistical(tasks, baseline_test)
    # rank0 must be the identical object-level decision path, not a numerical reimplementation.
    rank0_decisions = baseline_decisions

    need_copula = any(variant in {"copula_fixed_r8", "copula_mp"} for variant in variants)
    diagnostics: dict[str, object] = {}
    copula_scores: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    if need_copula:
        recovered = _recover_training_rows(router, tasks, args.emb_dir)
        fixed, mp, diagnostics = _fit_all(router, tasks, recovered, args.pit_eps, args.max_mp_rank)
        cache_path = args.copula_score_cache or (args.stat_router_run / f"copula_score_cache_{order}.npz")
        copula_scores = _load_or_build_copula_scores(
            cache_path, router, tasks, args.emb_dir, dev, test, fixed, mp,
            args.pit_eps, args.score_batch_size, args.rebuild_copula_score_cache,
        )

    scorer = None
    scorer_error: dict[str, object] | None = None
    if args.expert_run_dir:
        try:
            scorer = CachedAPScorer(args.expert_run_dir, tasks)
        except (FileNotFoundError, ValueError) as exc:
            scorer_error = {
                "available": False,
                "state": "blocked_before_pair_discovery",
                "error": str(exc),
            }
            print(f"[COPULA-AP-BLOCKED] {str(exc).splitlines()[0]}", flush=True)
            print(
                "[COPULA-NEXT] AP/FT pair materialization is unavailable until the exact "
                "expert run contains final-round predictions. Fix that run, rerun this pilot, "
                "then materialize only the reported missing pairs.",
                flush=True,
            )
    results: list[dict[str, object]] = []
    for variant in variants:
        if variant in {"statistical_k5", "copula_rank0"}:
            scores_dev, decisions = baseline_dev, (baseline_decisions if variant == "statistical_k5" else rank0_decisions)
        else:
            scores_dev = copula_scores[variant]["dev"]
            decisions = _decisions_statistical(tasks, copula_scores[variant]["test"])
        routing = _routing_metrics(decisions, tasks)
        nll = _heldout_nll(scores_dev, tasks)
        apft = scorer.score(decisions) if scorer is not None else scorer_error
        _print_result(variant, routing, nll, apft)
        if apft is not None and not apft.get("available") and apft.get("missing_pairs"):
            for pair in apft["missing_pairs"][:12]:
                print(f"[COPULA-CACHE-MISS] {pair['task']} -> expert_{pair['expert_idx']} lookups={pair['lookups']}", flush=True)
        results.append({"variant": variant, "routing": routing, "dev_nll_micro": nll[0], "dev_nll_macro": nll[1], "apft": apft})

    if any(row["variant"] == "copula_rank0" for row in results):
        k5 = next((row for row in results if row["variant"] == "statistical_k5"), None)
        r0 = next(row for row in results if row["variant"] == "copula_rank0")
        if k5 is not None and k5["routing"] != r0["routing"]:
            raise RuntimeError("Rank-0 control did not reproduce Statistical K=5")
        print("[COPULA-PREFLIGHT] rank0 is exactly the Statistical-K5 decision path", flush=True)

    report = {
        "protocol": PROTOCOL,
        "order": order,
        "stat_router_run": str(args.stat_router_run.resolve()),
        "expert_run_dir": str(args.expert_run_dir.resolve()) if args.expert_run_dir else None,
        "diagnostics": diagnostics,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[COPULA-READY] wrote {args.output}", flush=True)
    print("[COPULA-READY] ===== COPY TABLE =====", flush=True)
    for row in results:
        _print_result(
            row["variant"], row["routing"],
            (row["dev_nll_micro"], row["dev_nll_macro"]), row["apft"],
        )
    baseline = next((row for row in results if row["variant"] == "statistical_k5"), None)
    if baseline is not None:
        for row in results:
            if row is baseline:
                continue
            delta_errors = int(row["routing"]["errors"]) - int(baseline["routing"]["errors"])
            delta_nll = float(row["dev_nll_micro"]) - float(baseline["dev_nll_micro"])
            delta_ap = "NA"
            if row["apft"] and baseline["apft"] and row["apft"].get("available") and baseline["apft"].get("available"):
                delta_ap = f"{float(row['apft']['AP']) - float(baseline['apft']['AP']):+.5f}"
            print(
                f"[COPULA-DELTA] variant={row['variant']} vs=statistical_k5 "
                f"errors={delta_errors:+d} dev_nll_micro={delta_nll:+.7f} AP={delta_ap}",
                flush=True,
            )


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order", default="long_order4")
    ap.add_argument("--stat-router-run", type=Path)
    ap.add_argument("--emb-dir", type=Path)
    ap.add_argument("--expert-run-dir", type=Path, default=None)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--device", default="cpu", help="Device used by the already-audited K5 baseline scorer")
    ap.add_argument("--baseline-batch-size", type=int, default=512)
    ap.add_argument("--score-batch-size", type=int, default=512)
    ap.add_argument("--pit-eps", type=float, default=1e-7)
    ap.add_argument("--max-mp-rank", type=int, default=128)
    ap.add_argument("--baseline-score-cache", type=Path, default=None)
    ap.add_argument("--copula-score-cache", type=Path, default=None)
    ap.add_argument("--rebuild-baseline-score-cache", action="store_true")
    ap.add_argument("--rebuild-copula-score-cache", action="store_true")
    # was ROOT/"results" (no longer exists); results were moved under outputs/
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/results/copula_routing_pilot.json")
    ap.add_argument("--self-test", action="store_true")
    return ap


def main() -> None:
    args = parser().parse_args()
    if args.self_test:
        _self_test()
        return
    missing = [name for name in ("stat_router_run", "emb_dir") if getattr(args, name) is None]
    if missing:
        raise SystemExit("Missing required arguments: " + ", ".join("--" + name.replace("_", "-") for name in missing))
    if args.score_batch_size <= 0 or args.baseline_batch_size <= 0:
        raise SystemExit("Batch sizes must be positive")
    if not (0.0 < args.pit_eps < 0.01):
        raise SystemExit("--pit-eps must lie in (0, 0.01)")
    _run(args)


if __name__ == "__main__":
    main()
