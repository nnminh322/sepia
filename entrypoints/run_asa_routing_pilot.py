#!/usr/bin/env python3
"""Offline routing pilot for append-only signature admission (ASA).

This script deliberately does not train or load LoRA weights.  It consumes a
clean causal Statistical-K=5 router run plus cached dev/test embeddings, fits
small router controls, and always prints exact task-ID routing metrics.  When a
complete frozen-expert prediction cache is supplied it also prints exact cached
AP/FT; missing cache pairs are reported rather than fabricated.

The implementation is standalone so it can be installed in a Kaggle notebook
with one ``%%writefile`` cell without changing the production router.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sigroute.router.router import TBDPENRouter, _student_logpdf_diag_torch  # noqa: E402
from src.sigroute.evaluation.metrics_text import exact_match_score  # noqa: E402
from src.sigroute.evaluation.metrics_cl import cal_continue_learning_metrics  # noqa: E402
from src.sigroute.ablation.predict_ap import (  # noqa: E402
    PredCache,
    load_final_predictions,
)
from src.sigroute.ablation.config import ORDERS, normalize_order  # noqa: E402


PROTOCOL = "asa_routing_pilot_v1"
ALL_VARIANTS = (
    "statistical_k5",
    "bias_only",
    "margin_asa",
    "no_anchor_affine",
    "joint_affine",
    "raw_z_affine",
    "knn_1",
)
CORE_VARIANTS = ALL_VARIANTS[:5]


def _csv(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _parse_variants(value: str) -> list[str]:
    key = str(value).strip().lower()
    if key == "all":
        return list(ALL_VARIANTS)
    if key == "core":
        return list(CORE_VARIANTS)
    aliases = {
        "k5": "statistical_k5",
        "bias": "bias_only",
        "asa": "margin_asa",
        "no_anchor": "no_anchor_affine",
        "joint": "joint_affine",
        "raw_z": "raw_z_affine",
        "knn": "knn_1",
    }
    out: list[str] = []
    for item in _csv(key):
        item = aliases.get(item, item)
        if item not in ALL_VARIANTS:
            raise ValueError(f"Unknown variant {item!r}; expected all/core/{ALL_VARIANTS}")
        if item not in out:
            out.append(item)
    if not out:
        raise ValueError("No variants selected")
    return out


def _parse_seeds(value: str) -> list[int]:
    seeds = [int(item) for item in _csv(value)]
    if not seeds:
        raise ValueError("At least one seed is required")
    return seeds


def _support_tag(value: str) -> tuple[str, int | None]:
    key = str(value).strip().lower()
    if key in {"all", "full", "oracle"}:
        return "all", None
    count = int(key)
    if count <= 0:
        raise ValueError("Reservoir size must be positive")
    return f"b{count}", count


def _load_embedding(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing embedding cache: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "embeddings" not in data.files:
            raise ValueError(f"Embedding cache lacks 'embeddings': {path}")
        value = np.asarray(data["embeddings"], dtype=np.float32)
    if value.ndim != 2 or len(value) == 0:
        raise ValueError(f"Expected non-empty rank-2 embeddings, got {value.shape}: {path}")
    if not np.isfinite(value).all():
        raise ValueError(f"NaN/Inf embedding cache: {path}")
    return value


def _load_all_embeddings(
    emb_dir: Path,
    tasks: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    dev: dict[str, np.ndarray] = {}
    test: dict[str, np.ndarray] = {}
    dimension: int | None = None
    for task in tasks:
        dev[task] = _load_embedding(emb_dir / task / "dev.npz")
        test[task] = _load_embedding(emb_dir / task / "test.npz")
        for split, rows in (("dev", dev[task]), ("test", test[task])):
            if dimension is None:
                dimension = int(rows.shape[1])
            if rows.shape[1] != dimension:
                raise ValueError(
                    f"Embedding dimension changed for {task}/{split}: "
                    f"{rows.shape[1]} != {dimension}"
                )
    assert dimension is not None
    return dev, test, dimension


def _round_checkpoint(run_dir: Path, round_idx: int, task: str) -> Path:
    return run_dir / "outputs" / f"{round_idx}-{task}" / "saved_weights"


def _signature_digest(stats: object) -> str:
    digest = hashlib.sha256()
    components = getattr(stats, "components")
    digest.update(str(len(components)).encode())
    for component in components:
        digest.update(np.ascontiguousarray(component.mu, dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(component.var_shrunk, dtype=np.float64).tobytes())
        digest.update(
            np.asarray(
                [component.n, component.pi, component.df, component.delta],
                dtype=np.float64,
            ).tobytes()
        )
    return digest.hexdigest()


def _load_and_validate_signatures(
    run_dir: Path,
    tasks: Sequence[str],
    dimension: int,
    device: str,
) -> TBDPENRouter:
    checkpoints = [_round_checkpoint(run_dir, idx, task) for idx, task in enumerate(tasks, 1)]
    missing = [str(path / "tbdpen_stats.npz") for path in checkpoints if not (path / "tbdpen_stats.npz").is_file()]
    if missing:
        raise FileNotFoundError(
            "Statistical K=5 causal checkpoints are incomplete. First missing:\n  "
            + "\n  ".join(missing[:4])
        )

    final_router = TBDPENRouter(
        d=dimension,
        device=device,
        deterministic_inference=True,
    )
    final_router.load(str(checkpoints[-1]))
    final_ids = [str(item) for item in final_router.signatures]
    if final_ids != list(tasks):
        raise ValueError(f"Final router task order mismatch: {final_ids} != {list(tasks)}")
    if final_router.K != 5 or final_router.router_mode != "score":
        raise ValueError(
            "ASA must be anchored to a clean Statistical K=5 score router; "
            f"loaded K={final_router.K}, mode={final_router.router_mode!r}"
        )
    if final_router.score_dist != "student_t":
        raise ValueError(f"Expected Student-t signatures, got {final_router.score_dist!r}")

    final_hashes = {task: _signature_digest(final_router.signatures[task]) for task in tasks}
    for idx, (task, checkpoint) in enumerate(zip(tasks, checkpoints), 1):
        router = TBDPENRouter(d=dimension, device="cpu", deterministic_inference=True)
        router.load(str(checkpoint))
        prefix = list(tasks[:idx])
        ids = [str(item) for item in router.signatures]
        if ids != prefix:
            raise ValueError(f"Round-{idx} signature order mismatch: {ids} != {prefix}")
        if router.K != 5 or router.router_mode != "score":
            raise ValueError(
                f"Round-{idx} is not clean Statistical K=5: K={router.K}, mode={router.router_mode}"
            )
        for old_task in prefix:
            if _signature_digest(router.signatures[old_task]) != final_hashes[old_task]:
                raise ValueError(
                    f"Signature drift detected for {old_task!r} at round {idx}; "
                    "cannot reuse final score cache causally"
                )
    print(
        f"[ASA-PREFLIGHT] clean Statistical K=5 prefixes verified: "
        f"{len(tasks)} rounds, d={dimension}",
        flush=True,
    )
    return final_router


@torch.no_grad()
def _score_embeddings(
    router: TBDPENRouter,
    embeddings: np.ndarray,
    tasks: Sequence[str],
    device: str,
    batch_size: int,
) -> np.ndarray:
    rows: list[np.ndarray] = []
    dev = torch.device(device)
    for start in range(0, len(embeddings), batch_size):
        h = torch.from_numpy(embeddings[start : start + batch_size]).to(dev)
        task_scores: list[torch.Tensor] = []
        d_float = float(h.shape[1])
        for task in tasks:
            component_scores: list[torch.Tensor] = []
            for component in router.signatures[task].components:
                mu = torch.as_tensor(component.mu, dtype=h.dtype, device=dev)
                scale = torch.as_tensor(component.scale_diag, dtype=h.dtype, device=dev)
                ell = _student_logpdf_diag_torch(
                    h,
                    mu,
                    scale,
                    component.df,
                    average=True,
                    score_dist="student_t",
                )
                ell = ell + math.log(component.pi + 1e-12) / d_float
                component_scores.append(ell)
            stacked = torch.stack(component_scores, dim=1)
            task_scores.append(torch.logsumexp(stacked * d_float, dim=1) / d_float)
        rows.append(torch.stack(task_scores, dim=1).float().cpu().numpy())
    result = np.concatenate(rows, axis=0).astype(np.float32, copy=False)
    if result.shape != (len(embeddings), len(tasks)) or not np.isfinite(result).all():
        raise RuntimeError(f"Invalid score matrix {result.shape}")
    return result


def _score_cache_manifest(
    router: TBDPENRouter,
    tasks: Sequence[str],
    emb_dir: Path,
) -> dict[str, object]:
    return {
        "protocol": PROTOCOL,
        "tasks": list(tasks),
        "embedding_dir": str(emb_dir.resolve()),
        "signature_sha256": {
            task: _signature_digest(router.signatures[task]) for task in tasks
        },
    }


def _load_or_build_score_cache(
    cache_path: Path,
    router: TBDPENRouter,
    tasks: Sequence[str],
    emb_dir: Path,
    dev_embeddings: dict[str, np.ndarray],
    test_embeddings: dict[str, np.ndarray],
    device: str,
    batch_size: int,
    rebuild: bool,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    manifest = _score_cache_manifest(router, tasks, emb_dir)
    manifest_raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    if cache_path.is_file() and not rebuild:
        with np.load(cache_path, allow_pickle=False) as data:
            stored_manifest = str(np.asarray(data["manifest_json"]).item())
            if stored_manifest != manifest_raw:
                raise ValueError(
                    f"Score cache provenance mismatch: {cache_path}. "
                    "Use --rebuild-score-cache or a new path."
                )
            dev_scores = {
                task: np.asarray(data[f"dev::{task}"], dtype=np.float32) for task in tasks
            }
            test_scores = {
                task: np.asarray(data[f"test::{task}"], dtype=np.float32) for task in tasks
            }
        for task in tasks:
            if dev_scores[task].shape != (len(dev_embeddings[task]), len(tasks)):
                raise ValueError(f"Stale dev score shape for {task}: {dev_scores[task].shape}")
            if test_scores[task].shape != (len(test_embeddings[task]), len(tasks)):
                raise ValueError(f"Stale test score shape for {task}: {test_scores[task].shape}")
        print(f"[ASA-CACHE] loaded {cache_path}", flush=True)
        return dev_scores, test_scores

    dev_scores: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}
    for idx, task in enumerate(tasks, 1):
        print(f"[ASA-CACHE] scoring {idx}/{len(tasks)} {task}: dev", flush=True)
        dev_scores[task] = _score_embeddings(
            router, dev_embeddings[task], tasks, device, batch_size
        )
        print(f"[ASA-CACHE] scoring {idx}/{len(tasks)} {task}: test", flush=True)
        test_scores[task] = _score_embeddings(
            router, test_embeddings[task], tasks, device, batch_size
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "manifest_json": np.asarray(manifest_raw),
    }
    payload.update({f"dev::{task}": value for task, value in dev_scores.items()})
    payload.update({f"test::{task}": value for task, value in test_scores.items()})
    np.savez_compressed(cache_path, **payload)
    print(f"[ASA-CACHE] wrote {cache_path}", flush=True)
    return dev_scores, test_scores


def _normalized_z(value: np.ndarray) -> np.ndarray:
    x = np.asarray(value, dtype=np.float32)
    centered = x - x.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.square(centered).mean(axis=1, keepdims=True) + 1e-6)
    return centered / rms / math.sqrt(float(x.shape[1]))


def _reservoir_indices(
    tasks: Sequence[str],
    dev_embeddings: dict[str, np.ndarray],
    budget: int | None,
    seed: int,
) -> dict[str, np.ndarray]:
    selected: dict[str, np.ndarray] = {}
    for idx, task in enumerate(tasks):
        n = len(dev_embeddings[task])
        if budget is None or budget >= n:
            selected[task] = np.arange(n, dtype=np.int64)
            continue
        rng = np.random.default_rng(int(seed) + 104729 * (idx + 1))
        selected[task] = np.sort(rng.choice(n, size=budget, replace=False)).astype(np.int64)
    return selected


def _lbfgs(
    parameters: Iterable[torch.nn.Parameter],
    objective,
    max_iter: int,
) -> float:
    params = list(parameters)
    optimizer = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=1e-8,
        tolerance_change=1e-11,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite convex admission loss")
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        final = float(objective().detach().cpu())
    if not np.isfinite(final):
        raise FloatingPointError("Non-finite final convex admission loss")
    return final


@dataclass
class SequentialHeadModel:
    coefficient: np.ndarray
    bias: np.ndarray
    raw_weight: np.ndarray | None
    losses: list[float]

    def logits(self, scores: np.ndarray, prefix: int, z: np.ndarray | None = None) -> np.ndarray:
        value = scores[:, :prefix] @ self.coefficient[:prefix, :prefix].T
        value = value + self.bias[:prefix]
        if self.raw_weight is not None:
            if z is None:
                raise ValueError("raw-z model requires embeddings")
            value = value + _normalized_z(z) @ self.raw_weight[:prefix].T
        return value


def _fit_sequential_model(
    variant: str,
    tasks: Sequence[str],
    dev_scores: dict[str, np.ndarray],
    dev_embeddings: dict[str, np.ndarray],
    reservoirs: dict[str, np.ndarray],
    ridge: float,
    max_iter: int,
    device: str,
) -> SequentialHeadModel:
    task_count = len(tasks)
    dimension = next(iter(dev_embeddings.values())).shape[1]
    coefficient = np.eye(task_count, dtype=np.float32)
    bias = np.zeros(task_count, dtype=np.float32)
    raw_weight = (
        np.zeros((task_count, dimension), dtype=np.float32)
        if variant == "raw_z_affine"
        else None
    )
    losses: list[float] = [0.0]
    dev = torch.device(device)

    for task_idx in range(1, task_count):
        current_task = tasks[task_idx]
        current_s = torch.as_tensor(dev_scores[current_task][:, : task_idx + 1], device=dev)
        current_z = torch.as_tensor(_normalized_z(dev_embeddings[current_task]), device=dev)
        c_old = torch.as_tensor(coefficient[:task_idx, :task_idx], device=dev)
        b_old = torch.as_tensor(bias[:task_idx], device=dev)
        raw_old = (
            torch.as_tensor(raw_weight[:task_idx], device=dev)
            if raw_weight is not None
            else None
        )

        def fixed_old_logits(s: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
            result = s[:, :task_idx] @ c_old.T + b_old
            if raw_old is not None:
                assert z is not None
                result = result + z @ raw_old.T
            return result

        h_current = torch.logsumexp(fixed_old_logits(current_s, current_z), dim=1)
        old_blocks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for old_idx in range(task_idx):
            old_task = tasks[old_idx]
            chosen = reservoirs[old_task]
            s = torch.as_tensor(dev_scores[old_task][chosen, : task_idx + 1], device=dev)
            z = torch.as_tensor(_normalized_z(dev_embeddings[old_task][chosen]), device=dev)
            h = torch.logsumexp(fixed_old_logits(s, z), dim=1)
            old_blocks.append((s, z, h))

        if variant == "bias_only":
            parameter = torch.nn.Parameter(torch.zeros(0, device=dev))
        elif variant == "margin_asa":
            parameter = torch.nn.Parameter(torch.zeros(task_idx, device=dev))
        elif variant == "no_anchor_affine":
            parameter = torch.nn.Parameter(torch.zeros(task_idx + 1, device=dev))
        elif variant == "raw_z_affine":
            parameter = torch.nn.Parameter(torch.zeros(dimension, device=dev))
        else:
            raise ValueError(f"Unsupported sequential variant: {variant}")
        intercept = torch.nn.Parameter(torch.zeros((), device=dev))

        def new_logit(s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            base = s[:, task_idx] + intercept
            if variant == "bias_only":
                return base
            if variant == "margin_asa":
                phi = s[:, task_idx : task_idx + 1] - s[:, :task_idx]
                return base + phi @ parameter
            if variant == "no_anchor_affine":
                return base + s @ parameter
            return base + z @ parameter

        def objective() -> torch.Tensor:
            positive = F.softplus(h_current - new_logit(current_s, current_z)).mean()
            negative = torch.zeros((), device=dev)
            for s, z, h in old_blocks:
                negative = negative + F.softplus(new_logit(s, z) - h).mean()
            macro_ce = (positive + negative) / float(task_idx + 1)
            return macro_ce + 0.5 * ridge * torch.square(parameter).sum()

        final_loss = _lbfgs([parameter, intercept], objective, max_iter)
        p = parameter.detach().float().cpu().numpy()
        b = float(intercept.detach().cpu())
        bias[task_idx] = b
        if variant == "margin_asa":
            coefficient[task_idx, :task_idx] = -p
            coefficient[task_idx, task_idx] = 1.0 + float(p.sum())
            row_sum = float(coefficient[task_idx, : task_idx + 1].sum())
            if not np.isclose(row_sum, 1.0, atol=1e-5):
                raise AssertionError(f"ASA gauge row does not sum to one: {row_sum}")
        elif variant == "no_anchor_affine":
            coefficient[task_idx, : task_idx + 1] += p
        elif variant == "raw_z_affine":
            assert raw_weight is not None
            raw_weight[task_idx] = p
        losses.append(final_loss)
        print(
            f"[ASA-FIT] {variant} round={task_idx + 1:02d}/{task_count} "
            f"task={current_task} loss={final_loss:.7f} |p|={np.linalg.norm(p):.5f} b={b:.5f}",
            flush=True,
        )
    return SequentialHeadModel(coefficient, bias, raw_weight, losses)


@dataclass
class JointModel:
    rounds: list[tuple[np.ndarray, np.ndarray]]
    losses: list[float]

    def logits(self, scores: np.ndarray, prefix: int) -> np.ndarray:
        coefficient, bias = self.rounds[prefix - 1]
        return scores[:, :prefix] @ coefficient.T + bias


def _fit_joint_model(
    tasks: Sequence[str],
    dev_scores: dict[str, np.ndarray],
    reservoirs: dict[str, np.ndarray],
    ridge: float,
    max_iter: int,
    device: str,
) -> JointModel:
    rounds: list[tuple[np.ndarray, np.ndarray]] = [
        (np.eye(1, dtype=np.float32), np.zeros(1, dtype=np.float32))
    ]
    losses = [0.0]
    dev = torch.device(device)
    for task_idx in range(1, len(tasks)):
        prefix = task_idx + 1
        blocks: list[tuple[torch.Tensor, torch.Tensor]] = []
        for owner_idx in range(prefix):
            task = tasks[owner_idx]
            chosen = (
                np.arange(len(dev_scores[task]), dtype=np.int64)
                if owner_idx == task_idx
                else reservoirs[task]
            )
            scores = torch.as_tensor(dev_scores[task][chosen, :prefix], device=dev)
            labels = torch.full((len(chosen),), owner_idx, dtype=torch.long, device=dev)
            blocks.append((scores, labels))
        residual = torch.nn.Parameter(torch.zeros(prefix, prefix, device=dev))
        raw_bias = torch.nn.Parameter(torch.zeros(prefix, device=dev))

        def objective() -> torch.Tensor:
            centered_bias = raw_bias - raw_bias.mean()
            loss = torch.zeros((), device=dev)
            for scores, labels in blocks:
                logits = scores + scores @ residual.T + centered_bias
                loss = loss + F.cross_entropy(logits, labels)
            loss = loss / float(prefix)
            return loss + 0.5 * ridge * torch.square(residual).sum()

        final_loss = _lbfgs([residual, raw_bias], objective, max_iter)
        with torch.no_grad():
            coefficient = (
                torch.eye(prefix, device=dev) + residual
            ).float().cpu().numpy()
            centered_bias = (raw_bias - raw_bias.mean()).float().cpu().numpy()
        rounds.append((coefficient, centered_bias))
        losses.append(final_loss)
        print(
            f"[ASA-FIT] joint_affine round={prefix:02d}/{len(tasks)} "
            f"task={tasks[task_idx]} loss={final_loss:.7f}",
            flush=True,
        )
    return JointModel(rounds, losses)


def _empty_decisions(task_count: int) -> list[list[np.ndarray | None]]:
    return [[None for _ in range(task_count)] for _ in range(task_count)]


def _decisions_statistical(
    tasks: Sequence[str],
    test_scores: dict[str, np.ndarray],
) -> list[list[np.ndarray | None]]:
    decisions = _empty_decisions(len(tasks))
    for round_idx in range(len(tasks)):
        prefix = round_idx + 1
        for owner_idx in range(prefix):
            decisions[round_idx][owner_idx] = np.argmax(
                test_scores[tasks[owner_idx]][:, :prefix], axis=1
            ).astype(np.int16)
    return decisions


def _decisions_sequential(
    model: SequentialHeadModel,
    tasks: Sequence[str],
    test_scores: dict[str, np.ndarray],
    test_embeddings: dict[str, np.ndarray],
) -> list[list[np.ndarray | None]]:
    decisions = _empty_decisions(len(tasks))
    for round_idx in range(len(tasks)):
        prefix = round_idx + 1
        for owner_idx in range(prefix):
            task = tasks[owner_idx]
            logits = model.logits(test_scores[task], prefix, test_embeddings[task])
            decisions[round_idx][owner_idx] = np.argmax(logits, axis=1).astype(np.int16)
    return decisions


def _decisions_joint(
    model: JointModel,
    tasks: Sequence[str],
    test_scores: dict[str, np.ndarray],
) -> list[list[np.ndarray | None]]:
    decisions = _empty_decisions(len(tasks))
    for round_idx in range(len(tasks)):
        prefix = round_idx + 1
        for owner_idx in range(prefix):
            task = tasks[owner_idx]
            decisions[round_idx][owner_idx] = np.argmax(
                model.logits(test_scores[task], prefix), axis=1
            ).astype(np.int16)
    return decisions


@torch.no_grad()
def _nearest_owner(
    queries: np.ndarray,
    memory: np.ndarray,
    owners: np.ndarray,
    device: str,
    query_batch: int,
) -> np.ndarray:
    dev = torch.device(device)
    memory_t = torch.from_numpy(memory).to(dev)
    memory_norm = torch.square(memory_t).sum(dim=1)
    owner_t = torch.from_numpy(owners.astype(np.int64)).to(dev)
    outputs: list[np.ndarray] = []
    for start in range(0, len(queries), query_batch):
        query = torch.from_numpy(queries[start : start + query_batch]).to(dev)
        dist = (
            torch.square(query).sum(dim=1, keepdim=True)
            + memory_norm.unsqueeze(0)
            - 2.0 * query @ memory_t.T
        )
        outputs.append(owner_t[dist.argmin(dim=1)].cpu().numpy())
    return np.concatenate(outputs).astype(np.int16)


def _decisions_knn(
    tasks: Sequence[str],
    dev_embeddings: dict[str, np.ndarray],
    test_embeddings: dict[str, np.ndarray],
    reservoirs: dict[str, np.ndarray],
    device: str,
    query_batch: int,
) -> list[list[np.ndarray | None]]:
    normalized_dev = {task: _normalized_z(value) for task, value in dev_embeddings.items()}
    normalized_test = {task: _normalized_z(value) for task, value in test_embeddings.items()}
    decisions = _empty_decisions(len(tasks))
    for round_idx in range(len(tasks)):
        prefix = round_idx + 1
        memory_rows: list[np.ndarray] = []
        memory_owner: list[np.ndarray] = []
        for owner_idx in range(prefix):
            task = tasks[owner_idx]
            selected = reservoirs[task]
            memory_rows.append(normalized_dev[task][selected])
            memory_owner.append(np.full(len(selected), owner_idx, dtype=np.int64))
        memory = np.concatenate(memory_rows, axis=0)
        owners = np.concatenate(memory_owner, axis=0)
        print(
            f"[ASA-KNN] round={prefix:02d}/{len(tasks)} memory={len(memory)}",
            flush=True,
        )
        for owner_idx in range(prefix):
            task = tasks[owner_idx]
            decisions[round_idx][owner_idx] = _nearest_owner(
                normalized_test[task], memory, owners, device, query_batch
            )
    return decisions


def _routing_metrics(
    decisions: list[list[np.ndarray | None]],
    tasks: Sequence[str],
) -> dict[str, object]:
    final = decisions[-1]
    per_task: dict[str, dict[str, int | float]] = {}
    total = correct = old_to_new = new_to_old = 0
    for owner_idx, task in enumerate(tasks):
        pred = final[owner_idx]
        assert pred is not None
        n = len(pred)
        hit = int(np.sum(pred == owner_idx))
        per_task[task] = {
            "correct": hit,
            "total": n,
            "accuracy": hit / n,
            "errors": n - hit,
        }
        total += n
        correct += hit
        old_to_new += int(np.sum(pred > owner_idx))
        new_to_old += int(np.sum(pred < owner_idx))
    macro = float(np.mean([value["accuracy"] for value in per_task.values()]))
    return {
        "correct": correct,
        "total": total,
        "errors": total - correct,
        "micro_accuracy": correct / total,
        "macro_accuracy": macro,
        "old_query_to_newer_expert": old_to_new,
        "new_query_to_older_expert": new_to_old,
        "per_task": per_task,
    }


class CachedAPScorer:
    def __init__(self, run_dir: Path, tasks: Sequence[str]):
        grouped = load_final_predictions(str(run_dir), list(tasks))
        self.tasks = list(tasks)
        self.refs = {task: [row["label"] for row in grouped[task]] for task in tasks}
        expected = {task: len(self.refs[task]) for task in tasks}
        self.cache = PredCache(str(run_dir), expected)

    def score(
        self,
        decisions: list[list[np.ndarray | None]],
    ) -> dict[str, object]:
        task_count = len(self.tasks)
        matrix = [[0.0 for _ in range(task_count)] for _ in range(task_count)]
        missing: Counter[tuple[str, int]] = Counter()
        for round_idx in range(task_count):
            for owner_idx in range(round_idx + 1):
                task = self.tasks[owner_idx]
                routed = decisions[round_idx][owner_idx]
                assert routed is not None
                refs = self.refs[task]
                if len(routed) != len(refs):
                    raise ValueError(
                        f"Prediction-cache/test mismatch for {task}: {len(routed)} != {len(refs)}"
                    )
                hits = 0
                for expert_idx in np.unique(routed):
                    expert_idx = int(expert_idx)
                    mask = np.flatnonzero(routed == expert_idx)
                    predictions = self.cache.get(task, expert_idx)
                    if predictions is None:
                        missing[(task, expert_idx)] += len(mask)
                        continue
                    hits += sum(exact_match_score(predictions[i], refs[i]) for i in mask)
                matrix[round_idx][owner_idx] = 100.0 * hits / len(refs)
        if missing:
            return {
                "available": False,
                "missing_lookups": int(sum(missing.values())),
                "missing_pairs": [
                    {"task": task, "expert_idx": expert, "lookups": count}
                    for (task, expert), count in missing.most_common()
                ],
            }
        raw = cal_continue_learning_metrics(matrix)
        return {
            "available": True,
            "AP": float(raw["Cl"]),
            "FT": float(raw["Fgt"]),
            "FWT": float(raw["Fwt"]),
            "BWT": float(raw["Bwt"]),
        }


def _print_result(variant: str, seed: int, routing: dict[str, object], apft: dict[str, object] | None) -> None:
    message = (
        f"[ASA-RESULT] variant={variant} seed={seed} "
        f"routing={100.0 * float(routing['micro_accuracy']):.4f}% "
        f"macro={100.0 * float(routing['macro_accuracy']):.4f}% "
        f"errors={routing['errors']}/{routing['total']} "
        f"old->new={routing['old_query_to_newer_expert']} "
        f"new->old={routing['new_query_to_older_expert']}"
    )
    if apft is None:
        message += " AP=NA FT=NA (no expert run supplied)"
    elif apft.get("available"):
        message += f" AP={apft['AP']:.5f} FT={apft['FT']:.5f}"
    else:
        message += f" AP=NA FT=NA missing_cache_lookups={apft['missing_lookups']}"
    print(message, flush=True)


def _run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    variants = _parse_variants(args.variants)
    seeds = _parse_seeds(args.seeds)
    support_name, budget = _support_tag(args.support)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; pass --device cpu")

    dev_embeddings, test_embeddings, dimension = _load_all_embeddings(args.emb_dir, tasks)
    router = _load_and_validate_signatures(
        args.stat_router_run, tasks, dimension, device
    )
    cache_path = args.score_cache or (
        args.stat_router_run / f"asa_score_cache_{order}.npz"
    )
    dev_scores, test_scores = _load_or_build_score_cache(
        cache_path,
        router,
        tasks,
        args.emb_dir,
        dev_embeddings,
        test_embeddings,
        device,
        args.score_batch_size,
        args.rebuild_score_cache,
    )
    # One direct equivalence check guards against a silently different scoring
    # convention in the standalone cache.
    probe = torch.from_numpy(dev_embeddings[tasks[0]][: min(8, len(dev_embeddings[tasks[0]]))]).to(device)
    with torch.no_grad():
        base, _, _, _ = router._anchor_logits_with_base(probe)
    max_diff = float(np.max(np.abs(base.float().cpu().numpy() - dev_scores[tasks[0]][: len(probe)])))
    if max_diff > 2e-5:
        raise RuntimeError(f"Standalone Statistical-K=5 score mismatch: max_abs={max_diff}")
    print(f"[ASA-PREFLIGHT] score equivalence max_abs={max_diff:.3e}", flush=True)

    ap_scorer = CachedAPScorer(args.expert_run_dir, tasks) if args.expert_run_dir else None
    report: dict[str, object] = {
        "protocol": PROTOCOL,
        "order": order,
        "tasks": tasks,
        "support": support_name,
        "ridge": args.ridge,
        "variants": variants,
        "seeds": seeds,
        "stat_router_run": str(args.stat_router_run.resolve()),
        "expert_run_dir": str(args.expert_run_dir.resolve()) if args.expert_run_dir else None,
        "results": [],
    }

    # K5 is deterministic and independent of reservoir seed; evaluate it once.
    k5_decisions = _decisions_statistical(tasks, test_scores)
    for seed in seeds:
        reservoirs = _reservoir_indices(tasks, dev_embeddings, budget, seed)
        for variant in variants:
            print(
                f"\n[ASA-RUN] order={order} support={support_name} seed={seed} variant={variant}",
                flush=True,
            )
            model_metadata: dict[str, object] = {}
            if variant == "statistical_k5":
                decisions = k5_decisions
            elif variant in {"bias_only", "margin_asa", "no_anchor_affine", "raw_z_affine"}:
                model = _fit_sequential_model(
                    variant,
                    tasks,
                    dev_scores,
                    dev_embeddings,
                    reservoirs,
                    args.ridge,
                    args.max_iter,
                    device,
                )
                decisions = _decisions_sequential(
                    model, tasks, test_scores, test_embeddings
                )
                model_metadata = {"fit_losses": model.losses}
            elif variant == "joint_affine":
                joint = _fit_joint_model(
                    tasks,
                    dev_scores,
                    reservoirs,
                    args.ridge,
                    args.max_iter,
                    device,
                )
                decisions = _decisions_joint(joint, tasks, test_scores)
                model_metadata = {"fit_losses": joint.losses}
            elif variant == "knn_1":
                decisions = _decisions_knn(
                    tasks,
                    dev_embeddings,
                    test_embeddings,
                    reservoirs,
                    device,
                    args.knn_query_batch,
                )
            else:
                raise AssertionError(variant)

            routing = _routing_metrics(decisions, tasks)
            apft = ap_scorer.score(decisions) if ap_scorer is not None else None
            _print_result(variant, seed, routing, apft)
            if apft is not None and not apft.get("available"):
                for pair in apft["missing_pairs"][:10]:
                    print(
                        f"[ASA-CACHE-MISS] {pair['task']} -> expert_{pair['expert_idx']} "
                        f"lookups={pair['lookups']}",
                        flush=True,
                    )
            report["results"].append(
                {
                    "variant": variant,
                    "seed": seed,
                    "routing": routing,
                    "apft": apft,
                    **model_metadata,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[ASA-READY] wrote {args.output}", flush=True)
    print("[ASA-READY] ===== COPY TABLE =====", flush=True)
    for row in report["results"]:
        routing = row["routing"]
        apft = row["apft"]
        _print_result(row["variant"], row["seed"], routing, apft)


def _self_test() -> None:
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    tasks = ["a", "b", "c"]
    dimension = 6
    dev_z = {task: rng.normal(idx, 0.5, size=(20, dimension)).astype(np.float32) for idx, task in enumerate(tasks)}
    test_z = {task: rng.normal(idx, 0.5, size=(12, dimension)).astype(np.float32) for idx, task in enumerate(tasks)}

    def scores(owner: int, n: int) -> np.ndarray:
        value = rng.normal(-1.0, 0.1, size=(n, len(tasks))).astype(np.float32)
        value[:, owner] += 0.5
        return value

    dev_s = {task: scores(idx, len(dev_z[task])) for idx, task in enumerate(tasks)}
    test_s = {task: scores(idx, len(test_z[task])) for idx, task in enumerate(tasks)}
    reservoirs = _reservoir_indices(tasks, dev_z, 8, 11)
    for variant in ("bias_only", "margin_asa", "no_anchor_affine", "raw_z_affine"):
        model = _fit_sequential_model(
            variant, tasks, dev_s, dev_z, reservoirs, 1e-3, 20, "cpu"
        )
        decisions = _decisions_sequential(model, tasks, test_s, test_z)
        metrics = _routing_metrics(decisions, tasks)
        assert metrics["total"] == 36
        if variant == "margin_asa":
            assert np.allclose(model.coefficient.sum(axis=1), 1.0, atol=1e-5)
    joint = _fit_joint_model(tasks, dev_s, reservoirs, 1e-3, 20, "cpu")
    assert _routing_metrics(_decisions_joint(joint, tasks, test_s), tasks)["total"] == 36
    knn = _decisions_knn(tasks, dev_z, test_z, reservoirs, "cpu", 16)
    assert _routing_metrics(knn, tasks)["total"] == 36
    print("[ASA-SELF-TEST] PASS", flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order", default="long_order4")
    ap.add_argument("--stat-router-run", type=Path)
    ap.add_argument("--emb-dir", type=Path)
    ap.add_argument("--expert-run-dir", type=Path, default=None)
    ap.add_argument("--variants", default="core", help="all, core, or comma-separated variants")
    ap.add_argument("--support", default="all", help="all or an integer reservoir size, e.g. 20")
    ap.add_argument("--seeds", default="42", help="comma-separated reservoir seeds")
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--max-iter", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--score-batch-size", type=int, default=512)
    ap.add_argument("--knn-query-batch", type=int, default=512)
    ap.add_argument("--score-cache", type=Path, default=None)
    ap.add_argument("--rebuild-score-cache", action="store_true")
    # was ROOT/"results" (no longer exists); results were moved under outputs/
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/results/asa_routing_pilot.json")
    ap.add_argument("--self-test", action="store_true")
    return ap


def main() -> None:
    args = parser().parse_args()
    if args.self_test:
        _self_test()
        return
    missing = [name for name in ("stat_router_run", "emb_dir") if getattr(args, name) is None]
    if missing:
        raise SystemExit("Missing required pilot arguments: " + ", ".join("--" + item.replace("_", "-") for item in missing))
    if args.ridge <= 0 or args.max_iter <= 0:
        raise SystemExit("--ridge and --max-iter must be positive")
    _run(args)


if __name__ == "__main__":
    main()
