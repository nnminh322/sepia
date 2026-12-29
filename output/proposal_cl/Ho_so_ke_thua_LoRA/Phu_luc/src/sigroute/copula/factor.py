"""Low-rank Gaussian-copula factor R = D + B B^T -- Eq(6)-(8), App §A.3.

CopulaFactor (with its `correction` METHOD -- E5: correction is a method of the
dataclass, it is NOT split into a correction.py) and fit_factor, both moved
VERBATIM from src/core/copula_factor.py:30/:78 (Đợt 5).

`feasible_rank` does not exist as a symbol (E4); the feasible-rank rule is the
`n < 3` early return and `max_rank = min(n - 2, d - 1, ...)` inside fit_factor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class CopulaFactor:
    """Per-component low-rank Gaussian-copula correlation factor R = D + B B^T.

    Stores only the Woodbury quantities needed to evaluate the correction; the
    full d x d matrix is never materialised. ``rank == 0`` means "no correction".
    """

    rank: int
    inv_diag: np.ndarray
    basis: np.ndarray
    core_inv: np.ndarray
    logdet: float
    mp_edge: float
    eigenvalues: np.ndarray

    def correction(self, g: np.ndarray) -> np.ndarray:
        """delta_a^(r)(z) = log N_R(g) - sum_j log N(g_j), via Woodbury.

        g : (B, d) Gaussianized rows. Returns (B,). At rank 0 returns exact zeros
        (the factorized-score nesting invariant).
        """
        if self.rank == 0:
            return np.zeros(len(g), dtype=np.float64)
        weighted = g * self.inv_diag.reshape(1, -1)
        projected = weighted @ self.basis
        quad_r = np.sum(g * weighted, axis=1)
        quad_r -= np.einsum("bi,ij,bj->b", projected, self.core_inv, projected, optimize=True)
        quad_i = np.sum(g * g, axis=1)
        return -0.5 * self.logdet - 0.5 * (quad_r - quad_i)


def fit_factor(g: np.ndarray, requested_rank: "int | None", max_mp_rank: int) -> CopulaFactor:
    """Fit the low-rank copula factor from Gaussianized training rows g (n x d).

    Feasible rank r_a = 0 if n<3 else min(requested, n-2, d-1). PPCA residual
    variance psi, unit-diagonal renormalization, and a fatal ValueError on a
    non-positive PPCA spike or non-PD Woodbury core (the paper's "rejected rather
    than silently fitted" policy). ``requested_rank is None`` selects the rank by
    the Marchenko-Pastur upper edge (ablation only).
    """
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
                f"MP selected rank={rank}, above max_mp_rank={max_mp_rank}; "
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
