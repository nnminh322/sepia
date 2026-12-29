"""Schäfer--Strimmer diagonal shrinkage for a signature component (App §A.2).

Moved VERBATIM from src/core/tbdpen_router.py (Đợt 5): _ss_diag_intensity_np:136
and _shrink_diag_np:175.

VARIANCE_FLOOR is the single source of truth for the new package (§2.0 rule 1:
it is read by _shrink_diag_np here AND by BayesianPrototypeComponent.__init__ in
signature/component.py, i.e. by two destination files, so it lives in exactly one
of them and the other imports it).  The identical literal in
src/core/tbdpen_router.py:133 could not be deleted -- verify/ast_equiv.py compares
the module-level statement list of an EXISTING module byte-for-byte, so removing
that assignment would be a structural change, and tests import the name from
there.  tests/test_signature_split_pins.py pins the two values equal.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

VARIANCE_FLOOR = 1e-8


def _ss_diag_intensity_np(samples: np.ndarray, var: np.ndarray) -> float:
    """Estimate common-variance shrinkage intensity from component samples.

    This is the target-aware specialization of the Schäfer--Strimmer analytic
    MSE estimator to a diagonal variance vector.  The covariance correction is
    required because the common-variance target is estimated from the same
    samples as the unrestricted variances.  The computation is O(nd) and never
    materializes the d-by-d covariance of sample variances.
    """
    X = np.asarray(samples, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != var.shape[0]:
        raise ValueError(
            f"samples must have shape (n, {var.shape[0]}), got {X.shape}"
        )
    n, d = X.shape
    if n < 3 or d <= 1:
        return 1.0

    centered_sq = (X - X.mean(axis=0, keepdims=True)) ** 2
    influence = centered_sq - centered_sq.mean(axis=0, keepdims=True)
    # If C_hat = n/(n-1)^3 * influence.T @ influence, then
    # tr(C_hat) - 1^T C_hat 1 / d is the target-dependence-corrected
    # numerator.  Row-centering computes it without forming C_hat.
    influence = influence - influence.mean(axis=1, keepdims=True)
    covariance_scale = n / float((n - 1) ** 3)
    numerator = covariance_scale * float(np.square(influence).sum())

    target = float(var.mean())
    denominator = float(np.square(var - target).sum())
    if (
        not np.isfinite(numerator)
        or not np.isfinite(denominator)
        or denominator <= 0.0
    ):
        return 1.0
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def _shrink_diag_np(
    var: np.ndarray,
    n: int,
    method: str = "ss_diag",
    *,
    samples: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Shrink diagonal variances and apply the numerical floor afterwards."""
    raw_var = np.asarray(var, dtype=np.float64)
    if raw_var.ndim != 1 or not np.isfinite(raw_var).all():
        raise ValueError("var must be a finite one-dimensional array")
    # Sample variances are non-negative; clip only round-off below zero.  The
    # positive numerical floor is deliberately applied after shrinkage.
    raw_var = np.maximum(raw_var, 0.0)
    method = str(method).lower()

    if method == "ss_diag":
        if samples is None:
            raise ValueError(
                "ss_diag shrinkage requires component samples; load a fitted "
                "component from stored var_shrunk instead"
            )
        delta = _ss_diag_intensity_np(samples, raw_var)
    elif method in {"ridge", "lw"}:
        # Legacy schedule retained solely for backward-compatible checkpoints
        # and the explicit robustness control.
        d = raw_var.shape[0]
        delta = d / (max(int(n), 1) + d + 1e-10)
    elif method in {"none", "off"}:
        delta = 0.0
    else:
        raise ValueError(
            f"unknown diagonal shrinkage method {method!r}; "
            "expected ss_diag|ridge|lw|none"
        )

    target = float(raw_var.mean())
    shrunk = (1.0 - delta) * raw_var + delta * target
    return np.maximum(shrunk, VARIANCE_FLOOR).astype(np.float64), float(delta)
