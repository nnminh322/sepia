"""Scoring densities for task signatures -- Eq(3) and Eq(4) (SigRoute §3.2).

TWO implementations of Eq(3) live here on purpose and MUST NOT be merged (E3):

  * the non-copula path  -- _student_logpdf_diag_np / _student_logpdf_diag_torch,
    moved VERBATIM from src/core/tbdpen_router.py:216/:244 (Đợt 5);
  * the copula path      -- component_raw_logpdf (Eq3) + logsumexp_rows (Eq4),
    moved VERBATIM from src/core/copula_factor.py:142/:163.  These two are the
    ones asserted byte-for-byte against the trusted offline reference
    run_copula_routing_pilot.py by tests/test_copula_router.py.

_normalize_score_dist (tbdpen_router.py:89) also lives here because it is the
shared validator of both paths: §2.0 rule 1 -- four call sites spread over three
destination files (scoring, component, router), so it gets exactly one home and
everybody else imports it.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def _normalize_score_dist(dist: str) -> str:
    """Validate and normalize one router's scoring distribution."""
    dist = str(dist).lower()
    if dist not in {"student_t", "gaussian"}:
        raise ValueError(f"score_dist must be student_t|gaussian, got {dist!r}")
    return dist


def _student_logpdf_diag_np(
    x: np.ndarray,
    mu: np.ndarray,
    scale: np.ndarray,
    df: float,
    average: bool = True,
    score_dist: str = "student_t",
) -> np.ndarray:
    X = np.asarray(x, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    scale = np.maximum(scale.astype(np.float64), 1e-8)
    diff2 = (X - mu.reshape(1, -1)) ** 2
    if _normalize_score_dist(score_dist) == "gaussian":
        log_norm = -0.5 * (math.log(2.0 * math.pi) + np.log(scale))
        logp = log_norm.reshape(1, -1) - 0.5 * diff2 / scale.reshape(1, -1)
    else:
        df = max(float(df), 2.0)
        log_norm = (
            math.lgamma((df + 1.0) / 2.0)
            - math.lgamma(df / 2.0)
            - 0.5 * (math.log(df * math.pi) + np.log(scale))
        )
        logp = log_norm.reshape(1, -1) - 0.5 * (df + 1.0) * np.log1p(diff2 / (df * scale.reshape(1, -1)))
    logp = logp.sum(axis=1)
    return logp / X.shape[1] if average else logp


def _student_logpdf_diag_torch(
    H: torch.Tensor,
    mu: torch.Tensor,
    scale: torch.Tensor,
    df: float,
    average: bool = True,
    score_dist: str = "student_t",
) -> torch.Tensor:
    scale = scale.clamp_min(1e-8)
    diff2 = (H - mu.unsqueeze(0)) ** 2
    if _normalize_score_dist(score_dist) == "gaussian":
        log_norm = (-0.5 * math.log(2.0 * math.pi)) - 0.5 * torch.log(scale)
        logp = log_norm.unsqueeze(0) - 0.5 * diff2 / scale.unsqueeze(0)
    else:
        df_val = max(float(df), 2.0)
        log_norm_const = (
            math.lgamma((df_val + 1.0) / 2.0)
            - math.lgamma(df_val / 2.0)
            - 0.5 * math.log(df_val * math.pi)
        )
        log_norm = log_norm_const - 0.5 * torch.log(scale)
        logp = log_norm.unsqueeze(0) - 0.5 * (df_val + 1.0) * torch.log1p(
            diff2 / (df_val * scale.unsqueeze(0))
        )
    logp = logp.sum(dim=-1)
    return logp / H.shape[-1] if average else logp


def component_raw_logpdf(rows: np.ndarray, component: object) -> np.ndarray:
    """Un-normalized component evidence e_{t,m}(z) = log pi + sum_k log t_nu(z_k).

    Not divided by d (the /d normalization is applied once after the mixture
    log-sum-exp). Matches Eq. component-evidence.
    """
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
    # No epsilon: pi = n_{t,m}/N_t with n_{t,m} >= 1 is strictly positive, and
    # BayesianPrototypeComponent floors it at 1e-12 on construction, so log(pi)
    # cannot see zero. The former `+ 1e-12` was an unconditional bias of
    # log(1 + 1e-12/pi) on every component evidence -- ~1e-6 for a small
    # component, far above float noise -- on the copula path, i.e. the default.
    ).sum(axis=1) + math.log(float(component.pi))


def logsumexp_rows(matrix: np.ndarray) -> np.ndarray:
    """Stable log-sum-exp over the component axis (axis=1)."""
    maximum = np.max(matrix, axis=1, keepdims=True)
    return maximum[:, 0] + np.log(np.exp(matrix - maximum).sum(axis=1))
