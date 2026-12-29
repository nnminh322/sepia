"""Component partition for a task signature (SigRoute §3.2, main L228).

Moved VERBATIM from src/core/tbdpen_router.py (Đợt 5, REFACTOR_PLAN §2.1b):
_fallback_kmeans_labels:44, _normalize_partition_mode:69,
_random_balanced_labels:79.  The `try/except ImportError` around sklearn's
KMeans deliberately did NOT come along: §2.0 rule 3 keeps that guard next to its
only consumer (BayesianPrototypeStatistics.fit), which stays in
src/core/tbdpen_router.py until Đợt 6.
"""
from __future__ import annotations

import numpy as np


def _fallback_kmeans_labels(
    X: np.ndarray,
    K: int,
    seed: int = 42,
    max_iter: int = 50,
) -> np.ndarray:
    N = X.shape[0]
    if K <= 1 or N <= 1:
        return np.zeros(N, dtype=np.int64)
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(N, size=K, replace=False)].astype(np.float32, copy=True)
    labels = np.zeros(N, dtype=np.int64)
    X32 = X.astype(np.float32, copy=False)
    for _ in range(max_iter):
        dists = ((X32[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dists.argmin(axis=1).astype(np.int64)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(K):
            mask = labels == k
            centers[k] = X32[mask].mean(axis=0) if mask.any() else X32[rng.integers(0, N)]
    return labels


def _normalize_partition_mode(mode: str) -> str:
    """Validate the opt-in component-partition control."""
    mode = str(mode).strip().lower().replace("-", "_")
    if mode not in {"kmeans", "random_balanced"}:
        raise ValueError(
            f"partition_mode must be kmeans|random_balanced, got {mode!r}"
        )
    return mode


def _random_balanced_labels(N: int, K: int, seed: int = 42) -> np.ndarray:
    """Assign a seeded random permutation to near-equal-sized components."""
    if K <= 1 or N <= 1:
        return np.zeros(N, dtype=np.int64)
    permutation = np.random.default_rng(seed).permutation(N)
    labels = np.empty(N, dtype=np.int64)
    labels[permutation] = np.arange(N, dtype=np.int64) % K
    return labels
