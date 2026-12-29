"""Gaussianization (PIT) for the low-rank copula correction -- Eq(5).

student_latent, moved VERBATIM from src/core/copula_factor.py:61 (Đợt 5).  scipy
is imported inside the function exactly as before.
"""
from __future__ import annotations

import numpy as np


def student_latent(rows: np.ndarray, component: object, eps: float) -> np.ndarray:
    """Gaussianize rows through the component's stored Student-t marginals (PIT).

    u_k = T_nu((z_k - mu_k)/s_k) ; g_k = Phi^{-1}(clip(u_k, eps, 1-eps)).
    Uses the SAME ``scale_diag`` and ``df`` as the marginal Student-t density, so
    the copula correction and the marginal it augments stay consistent.
    """
    from scipy.special import ndtri, stdtr

    scale = np.maximum(np.asarray(component.scale_diag, dtype=np.float64), 1e-12)
    standardized = (
        np.asarray(rows, dtype=np.float64) - component.mu.reshape(1, -1)
    ) / np.sqrt(scale.reshape(1, -1))
    probability = stdtr(max(float(component.df), 2.0), standardized)
    return ndtri(np.clip(probability, eps, 1.0 - eps))
