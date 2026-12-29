"""Protocol-neutral event, hashing and summary helpers for the directional-risk analysis.

Moved VERBATIM out of ``analysis/directional_risk.py`` (lines 57-216),
which stays the CLI entry point (``run_gpu_dr_analysis.sh:163,218,236,270`` invoke it
as a script) and re-imports every name from here, so its module surface is unchanged
and ``tests/test_directional_risk_analysis.py`` / ``pinned_rescore.py:171`` keep
resolving the SAME objects.

WHY THIS SET AND NOT MORE
-------------------------
These ten free functions are the only closed subgraph in that file: they call each
other and nothing else in the module.  They read no module global -- in particular
neither ``EVENT_PROTOCOL``/``_EVENT_ID_FIELDS`` (used only by ``main`` and
``build_events``) nor the ``_TIL`` ``sys.path`` anchor -- and they touch no
``__file__``, so nothing here is depth-sensitive and this module needs no path
bootstrap of its own (L4/R-23: a brand-new module may run only literal constants at
import time).

``analyze_pair_eligibility_and_proxy_distance`` was NOT moved even though it is a
free function: ``tests/test_directional_risk_analysis.py:125,154`` patch
``analysis.directional_risk._reconstruct_pretraining_router`` and
``._load_round_router`` by string, and a consumer that lives in another module
resolves those names in ITS globals, so the patch would silently stop reaching it.
Patched name and patched consumer stay in one module.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _json_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def event_set_hash(events: Sequence[dict]) -> str:
    identities = [
        [str(e["true_task"]), str(e["routed_task"]), int(e["sample_idx"])]
        for e in events
    ]
    return _json_hash(sorted(identities))


def routing_assignments_hash(routed: Dict[str, np.ndarray], task_order: Sequence[str]) -> str:
    rows = [[str(task), [str(x) for x in routed[str(task)].tolist()]] for task in task_order]
    return _json_hash(rows)


def routed_from_events(
    events: Sequence[dict], task_order: Sequence[str], n_per_task: Dict[str, int]
) -> Dict[str, np.ndarray]:
    routed = OrderedDict(
        (str(task), np.full(int(n_per_task[str(task)]), str(task), dtype=object))
        for task in task_order
    )
    seen = set()
    for event in events:
        u, t, sample = str(event["true_task"]), str(event["routed_task"]), int(event["sample_idx"])
        if (u, sample) in seen:
            raise ValueError(f"duplicate pinned event for {u} sample {sample}")
        if u not in routed or t not in routed or u == t:
            raise ValueError(f"invalid pinned route {u}->{t}")
        if sample < 0 or sample >= len(routed[u]):
            raise ValueError(f"pinned event index out of range: {u}[{sample}]")
        seen.add((u, sample))
        routed[u][sample] = t
    return routed


def load_pinned_events(
    path: str,
    expected_task_order: Optional[Sequence[str]] = None,
    expected_n_per_task: Optional[Dict[str, int]] = None,
) -> Tuple[List[dict], List[str], Dict[str, int], dict]:
    if os.path.isdir(path):
        path = os.path.join(path, "events.json")
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    task_order = [str(t) for t in payload["task_order"]]
    if expected_task_order is not None and task_order != [str(t) for t in expected_task_order]:
        raise ValueError("pinned event task_order does not match --task_order")
    n_per_task = {str(k): int(v) for k, v in payload["n_per_task"].items()}
    if expected_n_per_task is not None:
        expected = {str(k): int(v) for k, v in expected_n_per_task.items()}
        if n_per_task != expected:
            raise ValueError("pinned event sample counts do not match current test embeddings")
    routed_from_events(payload["events"], task_order, n_per_task)
    idx_of = {task: idx for idx, task in enumerate(task_order)}
    events = []
    for source in payload["events"]:
        u, t, sample = str(source["true_task"]), str(source["routed_task"]), int(source["sample_idx"])
        event = {"true_task": u, "routed_task": t, "sample_idx": sample,
                 "u_idx": idx_of[u], "t_idx": idx_of[t],
                 "direction": "lower" if idx_of[t] > idx_of[u] else "upper"}
        event["event_id"] = _json_hash([u, t, sample])
        events.append(event)
    return events, task_order, n_per_task, payload


def mean_ci95(values: Sequence[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"N": 0, "mean": None, "se": None, "ci95": None}
    mean = float(arr.mean())
    if arr.size == 1:
        return {"N": 1, "mean": mean, "se": None, "ci95": None}
    se = float(arr.std(ddof=1) / np.sqrt(arr.size))
    return {"N": int(arr.size), "mean": mean, "se": se,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


def _confusion_from_routed(
    routed: Dict[str, np.ndarray], task_order: Sequence[str]
) -> np.ndarray:
    idx_of = {str(task): idx for idx, task in enumerate(task_order)}
    conf = np.zeros((len(task_order), len(task_order)), dtype=np.int64)
    for u, preds in routed.items():
        for pred in preds:
            conf[idx_of[str(u)], idx_of[str(pred)]] += 1
    return conf


def _nearest_cosine_distances(queries: np.ndarray, references: np.ndarray) -> np.ndarray:
    """Chunked nearest-neighbour cosine distance; used only by opt-in anatomy."""
    q = np.asarray(queries, dtype=np.float32)
    r = np.asarray(references, dtype=np.float32)
    if len(q) == 0 or len(r) == 0:
        return np.zeros(0, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    r = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    out = np.empty(len(q), dtype=np.float32)
    for q0 in range(0, len(q), 128):
        qb = q[q0:q0 + 128]
        best = np.full(len(qb), -np.inf, dtype=np.float32)
        for r0 in range(0, len(r), 2048):
            best = np.maximum(best, (qb @ r[r0:r0 + 2048].T).max(axis=1))
        out[q0:q0 + len(qb)] = 1.0 - np.clip(best, -1.0, 1.0)
    return out


def _distance_summary(values: np.ndarray) -> Optional[dict]:
    if len(values) == 0:
        return None
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
    }


def summarize_proxy_distance_rows(rows: Sequence[dict]) -> dict:
    """Reduce pair diagnostics to exact, event-weighted mean distances."""

    valid = [
        row for row in rows
        if row.get("nearest_proxy_cosine_distance") is not None
        and row.get("nearest_random_matched_cosine_distance") is not None
        and int(row.get("N_actual_misroutes", 0)) > 0
    ]
    total_weight = sum(int(row["N_actual_misroutes"]) for row in valid)

    def weighted_mean(field: str) -> Optional[float]:
        if total_weight == 0:
            return None
        return float(sum(
            int(row["N_actual_misroutes"]) * float(row[field]["mean"])
            for row in valid
        ) / total_weight)

    proxy_mean = weighted_mean("nearest_proxy_cosine_distance")
    random_mean = weighted_mean("nearest_random_matched_cosine_distance")
    delta = (
        proxy_mean - random_mean
        if proxy_mean is not None and random_mean is not None else None
    )
    return {
        "pairs_total": len(rows),
        "pairs_with_distance": len(valid),
        "actual_misroutes_total": int(sum(
            int(row.get("N_actual_misroutes", 0)) for row in rows
        )),
        "actual_misroutes_scored": int(total_weight),
        "competitive_proxy_examples": int(sum(
            int(row.get("N_competitive_proxy", 0)) for row in rows
        )),
        "nearest_proxy_cosine_mean_weighted": proxy_mean,
        "nearest_random_cosine_mean_weighted": random_mean,
        "delta_proxy_minus_random": delta,
        "proxy_closer_than_random": delta < 0.0 if delta is not None else None,
    }
