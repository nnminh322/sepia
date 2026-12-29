"""One diagonal Student-t component of a task signature (SigRoute §3.2).

BayesianPrototypeComponent, moved VERBATIM from src/core/tbdpen_router.py:272
(Đợt 5).  Imports point one way only -- component.py -> copula/factor.py,
signature/scoring.py, signature/shrinkage.py -- so there is no cycle (E24).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from src.sigroute.copula.factor import CopulaFactor
from src.sigroute.signature.scoring import (
    _normalize_score_dist,
    _student_logpdf_diag_np,
)
from src.sigroute.signature.shrinkage import VARIANCE_FLOOR, _shrink_diag_np


class BayesianPrototypeComponent:
    """Diagonal component for factorized heavy-tailed Student-t scoring."""

    __slots__ = (
        "mu", "var", "var_shrunk", "scale_diag", "P_diag", "df", "pi", "n",
        "delta", "shrinkage", "component_id", "copula_factor",
    )

    def __init__(
        self,
        mu: np.ndarray,
        var: np.ndarray,
        n: int,
        pi: float,
        component_id: int = 0,
        shrinkage: str = "ss_diag",
        *,
        samples: Optional[np.ndarray] = None,
        var_shrunk: Optional[np.ndarray] = None,
        delta: Optional[float] = None,
    ):
        self.mu = np.asarray(mu, dtype=np.float64)
        self.var = np.maximum(np.asarray(var, dtype=np.float64), 0.0)
        self.n = int(max(n, 1))
        self.pi = float(max(pi, 1e-12))
        self.component_id = int(component_id)
        self.shrinkage = shrinkage
        if var_shrunk is not None:
            restored = np.asarray(var_shrunk, dtype=np.float64)
            if restored.shape != self.var.shape or not np.isfinite(restored).all():
                raise ValueError("stored var_shrunk is missing, non-finite, or has the wrong shape")
            if delta is None or not np.isfinite(delta):
                raise ValueError("stored analytic shrinkage requires a finite intensity")
            self.var_shrunk = np.maximum(restored, VARIANCE_FLOOR)
            self.delta = float(np.clip(delta, 0.0, 1.0))
        else:
            self.var_shrunk, self.delta = _shrink_diag_np(
                self.var,
                self.n,
                shrinkage,
                samples=samples,
            )
        self.df = float(max(self.n - 1, 3))
        self.scale_diag = (self.var_shrunk * (1.0 + 1.0 / max(self.n, 1))).astype(np.float64)
        self.P_diag = (1.0 / self.scale_diag).astype(np.float64)
        # Low-rank Gaussian-copula dependence factor (SigRoute closed-form router).
        # None => no correction (factorized / rank-0). Fit ONCE at add_task time
        # from this component's own training rows, then frozen (append-only).
        self.copula_factor = None

    def log_predictive(
        self,
        h: np.ndarray,
        average: bool = False,
        score_dist: str = "student_t",
    ) -> float:
        # Raw mixture energy e = sum_k log t + log(pi). With average=True, returns
        # the dimension-tempered routing logit ell = e / d (temper-after-mixture:
        # log(pi) lives INSIDE the 1/d normalization, so prior and likelihood keep
        # the same relative scale as in the underlying mixture).
        raw = float(
            _student_logpdf_diag_np(
                h,
                self.mu,
                self.scale_diag,
                self.df,
                average=False,
                score_dist=score_dist,
            )[0]
            + math.log(self.pi + 1e-12)
        )
        return raw / self.mu.size if average else raw

    def mahalanobis(self, h: np.ndarray) -> float:
        diff = h - self.mu
        return float(np.dot(diff * diff, self.P_diag))

    def sample(
        self,
        rng: np.random.Generator,
        n_samples: int,
        score_dist: str = "student_t",
    ) -> np.ndarray:
        # Sample from the same scoring family used by this router instance.
        if _normalize_score_dist(score_dist) == "gaussian":
            z = rng.standard_normal(size=(n_samples, self.mu.shape[0]))
        else:
            z = rng.standard_t(df=max(self.df, 2.0), size=(n_samples, self.mu.shape[0]))
        return self.mu.reshape(1, -1) + z * np.sqrt(self.scale_diag.reshape(1, -1))

    def to_dict(self) -> dict:
        payload = {
            "mu": self.mu,
            "var": self.var,
            "var_shrunk": self.var_shrunk,
            "n": self.n,
            "pi": self.pi,
            "component_id": self.component_id,
            "shrinkage": self.shrinkage,
            "delta": self.delta,
            "shrinkage_estimator_version": 1,
        }
        if self.copula_factor is not None:
            f = self.copula_factor
            payload["copula_factor"] = {
                "rank": int(f.rank),
                "inv_diag": np.asarray(f.inv_diag, dtype=np.float64),
                "basis": np.asarray(f.basis, dtype=np.float64),
                "core_inv": np.asarray(f.core_inv, dtype=np.float64),
                "logdet": float(f.logdet),
                "mp_edge": float(f.mp_edge),
                "eigenvalues": np.asarray(f.eigenvalues, dtype=np.float64),
            }
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> "BayesianPrototypeComponent":
        comp = cls(
            mu=data["mu"],
            var=data["var"],
            n=int(data["n"]),
            pi=float(data["pi"]),
            component_id=int(data.get("component_id", 0)),
            shrinkage=str(data.get("shrinkage", "ridge")),
            var_shrunk=data.get("var_shrunk"),
            delta=(float(data["delta"]) if "delta" in data else None),
        )
        cf = data.get("copula_factor")
        if cf is not None:
            comp.copula_factor = CopulaFactor(
                rank=int(cf["rank"]),
                inv_diag=np.asarray(cf["inv_diag"], dtype=np.float64),
                basis=np.asarray(cf["basis"], dtype=np.float64),
                core_inv=np.asarray(cf["core_inv"], dtype=np.float64),
                logdet=float(cf["logdet"]),
                mp_edge=float(cf["mp_edge"]),
                eigenvalues=np.asarray(cf["eigenvalues"], dtype=np.float64),
            )
        return comp


def bhattacharyya_diag(
    c1: "BayesianPrototypeComponent", c2: "BayesianPrototypeComponent"
) -> float:
    """Coordinate-averaged Bhattacharyya distance between two diagonal components.

    D_ab = (1/d) sum_k [ (mu_ak - mu_bk)^2 / (8 s_bar_k^2)
                         + (1/2) log( s_bar_k^2 / (s_ak s_bk) ) ],
    with s_bar_k^2 the mean of the two squared scales, clamped at 0 below.

    The 1/d normalization (rather than a sum) is what keeps the derived overlap
    exp(-D) on a usable scale at d=1024/4096 and matches the per-coordinate
    convention of the task score.

    Single definition on purpose: the router's topology graph and the
    teacher-admissibility statistic g_ut must not be able to drift apart.
    """
    s1 = np.maximum(c1.scale_diag, 1e-8)
    s2 = np.maximum(c2.scale_diag, 1e-8)
    s = 0.5 * (s1 + s2)
    diff = c1.mu - c2.mu
    term1 = 0.125 * np.mean((diff * diff) / s)
    term2 = 0.5 * np.mean(np.log(s) - 0.5 * (np.log(s1) + np.log(s2)))
    return float(max(term1 + term2, 0.0))
