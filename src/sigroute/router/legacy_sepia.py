"""
LEGACY geometry-anchored residual router -- superseded, NOT the paper's method.

This is the abandoned learned-residual predecessor of the SigRoute router in
``src/sigroute/router/router.py``.  It is kept only so the corresponding ablation
rung and the older LLaMA checkpoints stay reproducible.  Nothing here is
described in main.tex: the paper's router is training-free (closed-form
Student-t signatures plus a low-rank copula correction), whereas this one
trains an MLP on synthesized pseudo-samples.

What it does, for the ablation record:
  - multi-component anchor: K Gaussian components per expert (GMM, not a single
    centroid)
  - calibrated anchor logits: full Gaussian log-likelihood with log-det term and
    mixture weights
  - uncertainty gate plus a learned reliability network
  - residual scorer MLP: pointwise correction on top of the anchor posterior
  - statistical boundary synthesis: pseudo-representations drawn from the stored
    statistics to train that residual
  - no raw data or old embeddings retained: only sufficient statistics
    (mu, P, pi, n)

The design note this was written from (``sepia_r_proposal.tex``) is no longer in
the repository; the surviving specification is the ablation description in
supplementary.tex.
"""

from __future__ import annotations

import os
import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from sklearn.cluster import KMeans
except Exception:  # pragma: no cover - optional dependency fallback
    KMeans = None


HAS_CUDA = torch.cuda.is_available()
DEVICE_DEFAULT = "cuda" if HAS_CUDA else "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Ledoit-Wolf shrinkage (from srt_router_v2.py)
# ─────────────────────────────────────────────────────────────────────────────

def _shrink_lw(
    cov: torch.Tensor, n: int, d: int
) -> Tuple[torch.Tensor, float]:
    tr_s = cov.trace().item()
    sum_sq = (cov ** 2).sum().item()
    diag_sq = (torch.diag(cov) ** 2).sum().item()
    denom = n * (diag_sq - (tr_s / d) ** 2)
    if abs(denom) < 1e-10:
        delta = 1.0
    else:
        numerator = sum_sq - tr_s ** 2 / d
        delta = max(0.0, min(1.0, numerator / denom))
    target = (tr_s / d) * torch.eye(d, device=cov.device, dtype=cov.dtype)
    return (1 - delta) * cov + delta * target, float(delta)


def _shrink_ridge(cov: torch.Tensor, n: int, d: int) -> Tuple[torch.Tensor, float]:
    delta = d / (n + d + 1e-10)
    tr_s = cov.trace().item()
    target = (tr_s / d) * torch.eye(d, device=cov.device, dtype=cov.dtype)
    return (1 - delta) * cov + delta * target, float(delta)


def _shrink_diag(
    cov_diag: torch.Tensor,
    n: int,
    d: int,
    method: str = "ridge",
) -> Tuple[torch.Tensor, float]:
    """Shrink a diagonal covariance without materializing a d×d matrix."""
    cov_diag = cov_diag.clamp_min(1e-8)
    if method not in {"ridge", "lw"}:
        return cov_diag, 0.0
    delta = d / (n + d + 1e-10)
    target = cov_diag.mean()
    return (1 - delta) * cov_diag + delta * target, float(delta)


def _fallback_kmeans_labels(
    X: np.ndarray,
    K: int,
    seed: int = 42,
    max_iter: int = 50,
) -> np.ndarray:
    """Small deterministic KMeans fallback when scikit-learn is unavailable."""
    N = X.shape[0]
    if K <= 1 or N <= 1:
        return np.zeros(N, dtype=np.int64)

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(N, size=K, replace=False)
    centers = X[init_idx].astype(np.float32, copy=True)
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
            if mask.any():
                centers[k] = X32[mask].mean(axis=0)
            else:
                centers[k] = X32[rng.integers(0, N)]
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# Mixture Statistics (per expert)
# ─────────────────────────────────────────────────────────────────────────────

class MixtureComponent:
    """
    Single Gaussian component within an expert's mixture.

    Stores:
        mu:        centroid (d,)
        Sigma:     diagonal covariance (d,) before shrinkage
        Sigma_shrunk: shrunk diagonal covariance (d,)
        P_diag:    diagonal precision = 1/diag(Σ_shrunk) (d,) — for Mahalanobis
        Sigma_diag: diagonal covariance = Σ_shrunk (d,) — for sampling
        log_det_P: log|P| = -log|Σ_shrunk| scalar
        pi:        mixture weight (scalar)
        n:         number of samples in this component
    """

    __slots__ = (
        "mu", "Sigma", "Sigma_shrunk", "P_diag", "Sigma_diag", "log_det_P",
        "pi", "n", "shrinkage", "delta",
    )

    def __init__(
        self,
        mu: np.ndarray,
        Sigma: np.ndarray,
        pi: float,
        n: int,
        shrinkage: str = "ridge",
        pooled_P: Optional[torch.Tensor] = None,
    ):
        self.mu = mu.astype(np.float64)
        Sigma_arr = np.asarray(Sigma, dtype=np.float64)
        if Sigma_arr.ndim == 2:
            Sigma_arr = np.diag(Sigma_arr)
        self.Sigma = np.maximum(Sigma_arr, 1e-8).astype(np.float64)
        self.pi = float(pi)
        self.n = int(n)

        d = self.mu.shape[0]
        Sigma_shrunk_t, self.delta = self._shrink(
            torch.from_numpy(self.Sigma).float(), n, d, shrinkage, pooled_P
        )
        self.Sigma_shrunk = Sigma_shrunk_t.cpu().numpy().astype(np.float64)
        self.Sigma_diag = self.Sigma_shrunk.copy().astype(np.float64)
        # Precision diagonal = 1 / diag(Σ_shrunk)  (diagonal approx of Σ⁻¹)
        self.P_diag = (1.0 / (self.Sigma_diag + 1e-8)).astype(np.float64)
        self.shrinkage = shrinkage
        # log|P| = -log|Σ_shrunk|  (for Gaussian log-likelihood: +0.5*log|P|)
        self.log_det_P = -float(np.log(self.Sigma_diag + 1e-8).sum())

    @staticmethod
    def _shrink(
        cov_t: torch.Tensor,
        n: int,
        d: int,
        method: str,
        pooled_P: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, float]:
        if cov_t.ndim == 1:
            return _shrink_diag(cov_t, n, d, method)
        if method == "lw":
            return _shrink_lw(cov_t, n, d)
        elif method == "ridge":
            return _shrink_ridge(cov_t, n, d)
        else:
            return cov_t, 0.0

    def component_logit(self, h: np.ndarray) -> float:
        """
        z^0_{e,k}(h) = -0.5*(h-μ)ᵀP(h-μ) + 0.5*log|P| + log π
        Uses diagonal precision approximation for efficiency:
            (h-μ)ᵀP(h-μ) ≈ Σ P_diag_i * (h_i-μ_i)²
        """
        diff = h - self.mu
        # Mahalanobis via diagonal precision (d=4096, avoid full matmul)
        mahal = np.dot(diff * diff, self.P_diag)
        return -0.5 * mahal + 0.5 * self.log_det_P + math.log(self.pi + 1e-12)

    def to_dict(self) -> dict:
        return {
            "mu": self.mu,
            "Sigma": self.Sigma,
            "Sigma_diag": self.Sigma_diag,
            "pi": self.pi,
            "n": self.n,
            "shrinkage": self.shrinkage,
            "delta": self.delta,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MixtureComponent":
        # Note: we don't store P/Sigma separately, reconstruct from Sigma
        mu = data["mu"]
        Sigma = data.get("Sigma", data.get("Sigma_diag"))
        pi = data["pi"]
        n = data["n"]
        shrinkage = data.get("shrinkage", "ridge")
        obj = cls.__new__(cls)
        obj.mu = mu.astype(np.float64)
        Sigma_arr = np.asarray(Sigma, dtype=np.float64)
        if Sigma_arr.ndim == 2:
            Sigma_arr = np.diag(Sigma_arr)
        obj.Sigma = np.maximum(Sigma_arr, 1e-8).astype(np.float64)
        obj.pi = float(pi)
        obj.n = int(n)
        obj.shrinkage = shrinkage
        obj.delta = float(data.get("delta", 0.0))
        d = mu.shape[0]
        # Reconstruct from Sigma (no pooled_P on load — approximate)
        Sigma_t = torch.from_numpy(obj.Sigma).float()
        Sigma_shrunk_t, _ = cls._shrink(Sigma_t, n, d, shrinkage, None)
        obj.Sigma_shrunk = Sigma_shrunk_t.cpu().numpy().astype(np.float64)
        obj.Sigma_diag = obj.Sigma_shrunk.copy().astype(np.float64)
        obj.P_diag = (1.0 / (obj.Sigma_diag + 1e-8)).astype(np.float64)
        obj.log_det_P = -float(np.log(obj.Sigma_diag + 1e-8).sum())
        return obj


class MixtureStatistics:
    """
    GMM statistics for one expert (task).

    Fits K components via KMeans on embeddings, stores sufficient statistics.
    Supports incremental update of pooled statistics across experts.
    """

    def __init__(
        self,
        task_id: Union[int, str],
        shrinkage: str = "ridge",
        device: Optional[str] = None,
    ):
        self.task_id = task_id
        self.shrinkage = shrinkage
        self.dev = torch.device(device or DEVICE_DEFAULT)
        self.components: List[MixtureComponent] = []
        self.n_total: int = 0

        # Pooled statistics across components (for shrinkage)
        self._mu_pool_t: Optional[torch.Tensor] = None
        self._Sigma_pool_t: Optional[torch.Tensor] = None
        self._n_pool: int = 0
        self._P_pool_t: Optional[torch.Tensor] = None  # shrunk pooled precision

    def fit(
        self,
        embeddings: np.ndarray,
        K: int = 3,
        min_samples_per_cluster: int = 5,
        partition_seed: int = 42,
    ) -> None:
        """
        Fit K Gaussian components via KMeans clustering.

        Args:
            embeddings: (N, d) float array from frozen backbone
            K: number of mixture components
            min_samples_per_cluster: minimum samples per cluster
        """
        N, d = embeddings.shape
        K = min(K, N // min_samples_per_cluster)
        K = max(1, K)

        # KMeans clustering.  sklearn is optional so the training script does
        # not crash in minimal environments.
        if K == 1:
            labels = np.zeros(N, dtype=np.int64)
        elif KMeans is not None:
            kmeans = KMeans(n_clusters=K, random_state=int(partition_seed), n_init=10)
            labels = kmeans.fit_predict(embeddings)
        else:
            labels = _fallback_kmeans_labels(embeddings, K, seed=int(partition_seed))

        # Compute per-component statistics
        for k in range(K):
            mask = labels == k
            n_k = int(mask.sum())
            if n_k < 1:
                continue

            X_k = embeddings[mask]
            mu_k = X_k.mean(axis=0)

            # Diagonal covariance.  Materializing a 4096×4096 covariance per
            # component is not viable for LLM embeddings and is unnecessary
            # because routing/scoring only uses diagonal precision.
            Xc = X_k - mu_k
            if n_k > 1:
                Sigma_k = Xc.var(axis=0, ddof=1)
            else:
                Sigma_k = np.full(d, 1e-6, dtype=np.float64)
            Sigma_k = np.maximum(Sigma_k, 1e-6).astype(np.float64)

            pi_k = n_k / N

            comp = MixtureComponent(
                mu=mu_k,
                Sigma=Sigma_k,
                pi=pi_k,
                n=n_k,
                shrinkage=self.shrinkage,
                pooled_P=self._P_pool_t,  # may be None for first expert
            )
            self.components.append(comp)
            self.n_total += n_k

            # Update pooled statistics (Welford)
            self._update_pooled(
                torch.from_numpy(mu_k).float(),
                torch.from_numpy(Sigma_k).float(),
                n_k,
            )

    def _update_pooled(
        self,
        mu_new: torch.Tensor,
        Sigma_new: torch.Tensor,
        n_new: int,
    ) -> None:
        """Welford-style pooled mean and covariance update."""
        if Sigma_new.ndim == 2:
            Sigma_new = torch.diagonal(Sigma_new)
        Sigma_new = Sigma_new.float().clamp_min(1e-8)
        if self._n_pool == 0:
            self._mu_pool_t = mu_new.clone()
            self._Sigma_pool_t = Sigma_new.clone()
            self._n_pool = n_new
        else:
            total = self._n_pool + n_new
            mu_pool = (
                self._n_pool * self._mu_pool_t + n_new * mu_new
            ) / total
            delta = mu_new - self._mu_pool_t
            cross = (self._n_pool * n_new / total) * (delta * delta)
            Sigma_pool = (
                (self._n_pool - 1) * self._Sigma_pool_t
                + (n_new - 1) * Sigma_new
                + cross
            ) / max(total - 1, 1)
            self._mu_pool_t = mu_pool
            self._Sigma_pool_t = Sigma_pool
            self._n_pool = total

        # Update shrunk pooled precision
        d = self._mu_pool_t.shape[0]
        Sigma_shrunk, _ = _shrink_diag(self._Sigma_pool_t, self._n_pool, d, "ridge")
        self._P_pool_t = 1.0 / (Sigma_shrunk + 1e-8)

    def expert_logit(self, h: np.ndarray) -> float:
        """
        z^0_e(h) = log Σ_k exp(z^0_{e,k}(h))   [log-sum-exp]
        """
        if not self.components:
            return -1e9
        logits = np.array([comp.component_logit(h) for comp in self.components])
        # log-sum-exp with numerical stability
        max_logit = logits.max()
        return float(max_logit + np.log(np.sum(np.exp(logits - max_logit))))

    def component_weights(self, h: np.ndarray) -> np.ndarray:
        """
        a_{e,k}(h) = exp(z^0_{e,k}(h)) / Σ exp(z^0_{e,ℓ}(h))
        Returns (K,) softmax weights over components.
        """
        logits = np.array([comp.component_logit(h) for comp in self.components])
        logits -= logits.max()
        return np.exp(logits) / (np.exp(logits).sum() + 1e-12)

    def mahalanobis(self, h: np.ndarray, comp_idx: int) -> float:
        """Squared Mahalanobis distance using diagonal precision."""
        diff = h - self.components[comp_idx].mu
        return float(np.dot(diff * diff, self.components[comp_idx].P_diag))

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "components": [c.to_dict() for c in self.components],
            "n_total": self.n_total,
        }

    @classmethod
    def from_dict(cls, data: dict, shrinkage: str = "ridge") -> "MixtureStatistics":
        obj = cls(task_id=data["task_id"], shrinkage=shrinkage)
        for comp_data in data["components"]:
            obj.components.append(MixtureComponent.from_dict(comp_data))
        obj.n_total = int(data.get("n_total", 0))
        return obj


# ─────────────────────────────────────────────────────────────────────────────
# Uncertainty Gate + Reliability Network
# ─────────────────────────────────────────────────────────────────────────────

class UncertaintyGate(nn.Module):
    """
    Learned reliability gate γ(h) ∈ [0,1] + base uncertainty gate β(h).

    Input features (5 dims):
        [u, z0_top1, z0_top1 - z0_top2, dM_top1, dM_top2]

    where:
        u = 1 - (p_top1 - p_top2)       [uncertainty]
        z0_top1, z0_top2 = top-1/2 anchor logits
        dM_top1, dM_top2 = top-1/2 Mahalanobis distances

    Output: γ ∈ [0,1] (reliability scalar).
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        u: torch.Tensor,         # (B,)
        z0_top1: torch.Tensor,  # (B,)
        z0_gap: torch.Tensor,   # (B,)  z0_top1 - z0_top2
        dM_top1: torch.Tensor,  # (B,)
        dM_top2: torch.Tensor,  # (B,)
    ) -> torch.Tensor:
        """
        Returns γ ∈ [0,1], shape (B,).
        """
        feat = torch.stack([u, z0_top1, z0_gap, dM_top1, dM_top2], dim=1)  # (B, 5)
        return self.net(feat).squeeze(-1)  # (B,)


def base_beta(
    u: torch.Tensor,
    beta_min: float = 0.0,
    tau: float = 0.1,
    a: float = 10.0,
) -> torch.Tensor:
    """
    Base uncertainty gate:
        β(h) = β_min + (1 - β_min) * sigmoid(a * (u - τ))

    Args:
        u: uncertainty scalar (B,) in [0, 1]
        beta_min: minimum gate value (default 0.0)
        tau: uncertainty threshold
        a: gate steepness

    Returns: β ∈ [β_min, 1], shape (B,)
    """
    return beta_min + (1.0 - beta_min) * torch.sigmoid(a * (u - tau))


# ─────────────────────────────────────────────────────────────────────────────
# Residual Scorer
# ─────────────────────────────────────────────────────────────────────────────

class ResidualScorer(nn.Module):
    """
    Pointwise residual scorer: computes Δ_φ,e(h) per expert.

    Input features per (expert, component):
        r = [h - μ, P(h-μ), z0_e,k, p0_e, u]

    With K components, we compute a weighted sum of per-component scores
    using component softmax weights.

    Architecture:
        Shared MLP (2 layers, hidden=256) → scalar per (expert, component)
        Weighted average → Δ_φ,e
    """

    def __init__(self, d: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.d = d
        self.hidden_dim = hidden_dim

        # Input: (h-μ) d + P(h-μ) d + z0 + p0 + u = 2d + 3
        # For d=4096: 8195 input dims → use projected input
        self.proj = nn.Linear(d, 128, bias=False)
        # Projected input: 128 + 128 + 3 = 259 dims
        in_dim = 128 * 2 + 3

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        diff: torch.Tensor,      # (B, d)
        P_diff: torch.Tensor,    # (B, d)
        z0_k: torch.Tensor,      # (B,)
        p0_e: torch.Tensor,      # (B,)
        u: torch.Tensor,         # (B,)
    ) -> torch.Tensor:
        """
        Returns Δ for this expert, shape (B,).
        Uses input projection to handle d=4096 efficiently.
        """
        # Project high-dim geometric features
        diff_proj = self.proj(diff)           # (B, 128)
        Pdiff_proj = self.proj(P_diff)       # (B, 128)
        feat = torch.cat(
            [
                diff_proj,           # (B, 128)
                Pdiff_proj,          # (B, 128)
                z0_k.unsqueeze(1),  # (B, 1)
                p0_e.unsqueeze(1),  # (B, 1)
                u.unsqueeze(1),     # (B, 1)
            ],
            dim=1,
        )  # (B, 259)
        return self.mlp(feat).squeeze(-1)  # (B,)


# ─────────────────────────────────────────────────────────────────────────────
# Boundary Synthesis
# ─────────────────────────────────────────────────────────────────────────────

class BoundarySynthesizer:
    """
    Generates pseudo-representations from sufficient statistics for residual training.

    Two types of pseudo-samples:
      1. Confident anchor samples: from each component's Gaussian
      2. Boundary samples: interpolation between nearest component pairs
    """

    def __init__(
        self,
        n_confident: int = 50,
        n_boundary: int = 100,
        uncertainty_thresh: float = 0.1,
        boundary_thresh: float = 1.0,
        seed: int = 42,
    ):
        self.n_confident = n_confident
        self.n_boundary = n_boundary
        self.uncertainty_thresh = uncertainty_thresh
        self.boundary_thresh = boundary_thresh
        self.rng = np.random.default_rng(seed)

    def generate_confident_samples(
        self,
        stats: Dict[str, MixtureStatistics],
        expert_ids: List[str],
    ) -> List[Tuple[np.ndarray, str]]:
        """
        Generate confident anchor samples from each component.
        Returns list of (embedding, expert_id) tuples.
        """
        samples = []
        for eid in expert_ids:
            mix = stats.get(eid)
            if mix is None:
                continue
            for comp in mix.components:
                for _ in range(self.n_confident):
                    # Sample from component's Gaussian: h ~ N(μ, Σ)
                    # std = sqrt(diag(Σ_shrunk)) = sqrt(Sigma_diag)
                    z = self.rng.standard_normal(comp.mu.shape).astype(np.float64)
                    h = comp.mu + z * np.sqrt(comp.Sigma_diag + 1e-8)
                    samples.append((h, eid))
        return samples

    def generate_boundary_samples(
        self,
        stats: Dict[str, MixtureStatistics],
        expert_ids: List[str],
    ) -> List[Tuple[np.ndarray, str, str, float]]:
        """
        Generate boundary samples between nearest component pairs across experts.
        Uses linear interpolation in whitened space.

        Returns: list of (embedding, expert_i, expert_j, q_i) where q_i is
        the soft label (proximity to expert_i based on Mahalanobis).
        """
        samples = []
        all_comps = []
        for eid in expert_ids:
            mix = stats.get(eid)
            if mix is None:
                continue
            for comp in mix.components:
                all_comps.append((eid, comp))

        if len(all_comps) < 2:
            return samples

        # Find nearest pairs: sort by Mahalanobis distance between centroids
        pairs = []
        for i in range(len(all_comps)):
            for j in range(i + 1, len(all_comps)):
                e_i, comp_i = all_comps[i]
                e_j, comp_j = all_comps[j]
                diff = comp_i.mu - comp_j.mu
                # Approximate Mahalanobis with diagonal P
                P_avg = 0.5 * (comp_i.P_diag + comp_j.P_diag)
                d_ij = np.dot(diff * diff, P_avg)
                pairs.append((i, j, d_ij))

        # Sort by distance, take top-N pairs
        pairs.sort(key=lambda x: x[2])
        top_pairs = pairs[: self.n_boundary]

        for i_idx, j_idx, _ in top_pairs:
            e_i, comp_i = all_comps[i_idx]
            e_j, comp_j = all_comps[j_idx]

            for _ in range(self.n_boundary // max(len(top_pairs), 1) + 1):
                alpha = self.rng.random()
                # Linear interpolation in original space (no whitening for simplicity)
                h = (1 - alpha) * comp_i.mu + alpha * comp_j.mu
                # Add small noise
                noise = self.rng.standard_normal(h.shape).astype(np.float64) * 0.01
                h = h + noise

                # Soft label based on anchor Mahalanobis
                d_i = float(np.dot((h - comp_i.mu) ** 2, comp_i.P_diag))
                d_j = float(np.dot((h - comp_j.mu) ** 2, comp_j.P_diag))
                q_i = 1.0 / (1.0 + math.exp(max(min(d_i - d_j, 60.0), -60.0)))

                samples.append((h, e_i, e_j, q_i))

        return samples


# ─────────────────────────────────────────────────────────────────────────────
# Legacy residual router (superseded by src/sigroute/router/router.py)
# ─────────────────────────────────────────────────────────────────────────────

class SEPIARouter(nn.Module):
    """
    Legacy geometry-anchored residual router (superseded, not in the paper).

    Architecture:
        1. Mixture anchor: K-Gaussian per expert → z^0_e(h), p_0(e|h)
        2. Uncertainty gate: β(h) * γ(h)
        3. Residual scorer: f_φ(r) → Δ_φ,e(h)
        4. Posterior: p(e|h) = softmax(z^0_e + β*γ*Δ_φ,e)
        5. Hard routing at inference: e* = argmax p(e|h)

    Storage:
        - Only sufficient statistics (μ, Σ, π, n) per component
        - Residual scorer weights (small MLP)
        - Reliability gate weights (small MLP)
        - NO raw data, NO old embeddings
    """

    def __init__(
        self,
        d: int,
        K: int = 3,
        shrinkage: str = "ridge",
        beta_min: float = 0.0,
        tau: float = 0.1,
        gate_a: float = 10.0,
        residual_hidden: int = 256,
        reliability_hidden: int = 64,
        device: Optional[str] = None,
        # Boundary synthesis
        n_confident: int = 50,
        n_boundary: int = 100,
        # Residual training
        residual_lr: float = 1e-3,
        residual_epochs: int = 5,
        lambda_anchor: float = 0.5,
        eta_boundary: float = 0.5,
        boundary_thresh: float = 1.0,
        partition_seed: int = 42,
        **kwargs,
    ):
        """
        Args:
            d: embedding dimension
            K: number of mixture components per expert
            shrinkage: 'ridge' or 'lw'
            beta_min, tau, gate_a: uncertainty gate hyperparameters
            residual_hidden: hidden dim for residual scorer MLP
            reliability_hidden: hidden dim for reliability MLP
            n_confident, n_boundary: pseudo-sample counts
            residual_lr, residual_epochs: optimizer settings
            lambda_anchor, eta_boundary: loss weights
        """
        super().__init__()
        if shrinkage not in {"ridge", "lw", "none"}:
            raise ValueError(
                "SEPIARouter supports shrinkage='ridge', 'lw', or 'none'; "
                f"got {shrinkage!r}. ss_diag is a TBDPENRouter-only estimator."
            )
        self.d = d
        self.K = K
        self.shrinkage = shrinkage
        self.beta_min = beta_min
        self.tau = tau
        self.gate_a = gate_a
        self._device_str = device or DEVICE_DEFAULT

        # Expert statistics: {expert_id: MixtureStatistics}
        self._stats: Dict[str, MixtureStatistics] = {}

        # Shared residual scorer (expert-conditioned via input features, not separate weights)
        self.residual_scorer = ResidualScorer(
            d=d, hidden_dim=128, dropout=0.1,
        )

        # Reliability gate
        self.reliability_gate = UncertaintyGate(hidden_dim=reliability_hidden)

        # Every stochastic operation of this router derives from one seed, so a
        # different run seed yields a genuinely independent router.
        self.partition_seed = int(partition_seed)
        self.rng = np.random.default_rng(self.partition_seed)

        # Boundary synthesizer
        self.boundary_synth = BoundarySynthesizer(
            n_confident=n_confident,
            n_boundary=n_boundary,
            boundary_thresh=boundary_thresh,
            seed=self.partition_seed,
        )

        # Residual training settings
        self.residual_lr = residual_lr
        self.residual_epochs = residual_epochs
        self.lambda_anchor = lambda_anchor
        self.eta_boundary = eta_boundary

        # Cached expert list
        self._expert_ids: List[str] = []

        self.to(torch.device(self._device_str))

    @property
    def dev(self) -> torch.device:
        """Dynamic device property to stay in sync with model parameters."""
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device(self._device_str)

    @property
    def device(self) -> str:
        return str(self.dev)

    # ─── Task registration ────────────────────────────────────────────────────

    def add_task(
        self,
        task_id: Union[int, str],
        h_train: np.ndarray,
    ) -> MixtureStatistics:
        """
        Fit K mixture components for the new task's embeddings.

        Args:
            task_id: task identifier
            h_train: (N, d) embeddings from frozen backbone

        Returns:
            MixtureStatistics for this task
        """
        mix = MixtureStatistics(
            task_id=task_id,
            shrinkage=self.shrinkage,
            device=self.device,
        )
        mix.fit(h_train, K=self.K, partition_seed=self.partition_seed)

        self._stats[str(task_id)] = mix
        self._expert_ids = list(self._stats.keys())
        return mix

    # ─── Forward: anchor computation ─────────────────────────────────────────

    def _anchor_logits(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute anchor logits z^0_e for each expert.

        Args:
            H: (B, d) embeddings

        Returns:
            logits: (B, E) anchor logits per expert
            posteriors: (B, E) softmax posteriors p_0(e|h)
            mahalanobis: (B, E) min Mahalanobis distance per expert
        """
        B = H.shape[0]
        E = len(self._expert_ids)

        # Convert to numpy for statistics computation (cast float() to avoid bfloat16 → numpy error)
        H_np = H.detach().float().cpu().numpy()
        logits_np = np.full((B, E), -1e9, dtype=np.float64)
        mahal_np = np.full((B, E), float("inf"), dtype=np.float32)

        for e_idx, eid in enumerate(self._expert_ids):
            mix = self._stats[eid]
            # Collect all component logits for this expert → log-sum-exp (Eq.6)
            comp_logits_list = []
            for c_idx, comp in enumerate(mix.components):
                comp_logits = np.array(
                    [comp.component_logit(H_np[b]) for b in range(B)],
                    dtype=np.float64,
                )
                comp_logits_list.append(comp_logits)

                # Mahalanobis distance for batch (min over components)
                comp_mahal = np.array(
                    [mix.mahalanobis(H_np[b], c_idx) for b in range(B)],
                    dtype=np.float32,
                )
                mahal_np[:, e_idx] = np.minimum(mahal_np[:, e_idx], comp_mahal)

            # z^0_e(h) = log Σ_k exp(z^0_{e,k}(h))  — log-sum-exp
            if comp_logits_list:
                all_comp = np.stack(comp_logits_list, axis=0)  # (K, B)
                max_comp = all_comp.max(axis=0)  # (B,)
                logits_np[:, e_idx] = max_comp + np.log(
                    np.sum(np.exp(all_comp - max_comp), axis=0)
                )

        # Move to torch on correct device
        logits_t = torch.from_numpy(logits_np.astype(np.float32)).to(self.dev)
        mahal_t = torch.from_numpy(mahal_np).to(self.dev)
        posteriors = F.softmax(logits_t, dim=-1)
        return logits_t, posteriors, mahal_t

    def _compute_uncertainty(self, posteriors: torch.Tensor) -> torch.Tensor:
        """
        u(h) = 1 - (p_top1 - p_top2)

        Args:
            posteriors: (B, E) softmax posteriors

        Returns:
            u: (B,) uncertainty in [0, 1]
        """
        sorted_p, _ = posteriors.sort(dim=-1, descending=True)
        top1 = sorted_p[:, 0]
        if sorted_p.shape[1] > 1:
            top2 = sorted_p[:, 1]
        else:
            top2 = torch.zeros_like(top1)
        return 1.0 - (top1 - top2)

    # ─── Forward: residual correction ───────────────────────────────────────

    def _residual_scores(
        self,
        H: torch.Tensor,
        posteriors: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute residual correction Δ_φ,e for each expert.

        For efficiency: only scores top-2 experts per sample.
        """
        B = H.shape[0]
        E = len(self._expert_ids)

        # Detect model dtype
        model_dtype = next(self.residual_scorer.parameters()).dtype
        delta = torch.zeros((B, E), device=self.dev, dtype=model_dtype)

        # Convert H to numpy once (cast to float32 — numpy doesn't support bfloat16)
        H_np = H.detach().float().cpu().numpy()

        scorer = self.residual_scorer

        for e_idx, eid in enumerate(self._expert_ids):
            mix = self._stats[eid]

            for c_idx, comp in enumerate(mix.components):
                # Geometric features
                mu_t = torch.from_numpy(comp.mu).to(self.dev).to(model_dtype)  # (d,)
                P_diag_t = torch.from_numpy(comp.P_diag).to(self.dev).to(model_dtype)  # (d,)

                diff = H - mu_t.unsqueeze(0)              # (B, d)
                P_diff = diff * P_diag_t.unsqueeze(0)    # (B, d)

                # Component logits for batch (vectorized)
                comp_logits_np = np.array(
                    [comp.component_logit(H_np[b]) for b in range(B)],
                    dtype=np.float32,
                )
                z0_k = torch.from_numpy(comp_logits_np).to(self.dev).to(model_dtype)  # (B,)

                # Softmax weights over components
                all_logits_np = np.array(
                    [[c.component_logit(H_np[b]) for b in range(B)] for c in mix.components],
                    dtype=np.float32,
                )  # (K, B)
                all_logits_t = torch.from_numpy(all_logits_np).to(self.dev).to(model_dtype)
                all_logits_t = all_logits_t - all_logits_t.max(dim=0, keepdim=True)[0]
                a_k = F.softmax(all_logits_t, dim=0).T  # (B, K)
                a_c = a_k[:, c_idx]  # (B,)

                p0_e = posteriors[:, e_idx].to(model_dtype)
                u_cast = u.to(model_dtype)

                # Per-component residual score (shared scorer, expert-conditioned via input)
                delta_c = scorer(diff, P_diff, z0_k, p0_e, u_cast)  # (B,)

                # Weight by component posterior
                delta[:, e_idx] += a_c * delta_c

        return delta

    # ─── Main routing ─────────────────────────────────────────────────────────

    def forward(
        self,
        H: torch.Tensor,
        return_all: bool = False,
    ) -> Union[torch.Tensor, Tuple]:
        """
        Full legacy residual-router forward pass.

        Args:
            H: (B, d) embeddings from frozen backbone
            return_all: if True, return (preds, posteriors, metrics_dict)

        Returns:
            If return_all=False: (B,) predicted expert indices
            If return_all=True:  (preds, posteriors, {
                'u', 'beta', 'gamma', 'delta', 'anchor_logits',
                'mahalanobis', 'slot_idxs'
            })
        """
        if H.device != self.dev:
            H = H.to(self.dev)
        # Cast to model dtype to avoid Float/BFloat16 mismatch
        model_dtype = next(self.residual_scorer.parameters()).dtype
        H = H.to(model_dtype)

        # ── 1. Anchor logits & posteriors ─────────────────────────────────
        anchor_logits, posteriors, mahalanobis = self._anchor_logits(H)  # (B,E)
        
        # Cast to model dtype for reliability gate and residual scorer
        anchor_logits = anchor_logits.to(model_dtype)
        posteriors = posteriors.to(model_dtype)
        mahalanobis = mahalanobis.to(model_dtype)

        # ── 2. Uncertainty ─────────────────────────────────────────────────
        u = self._compute_uncertainty(posteriors)  # (B,)

        # ── 3. Base gate β ────────────────────────────────────────────────
        beta = base_beta(u, self.beta_min, self.tau, self.gate_a)  # (B,)

        # ── 4. Reliability gate γ ─────────────────────────────────────────
        # Get top-2 anchor logits for feature
        sorted_logits, sorted_idx = anchor_logits.sort(dim=-1, descending=True)
        z0_top1 = sorted_logits[:, 0]
        if sorted_logits.shape[1] > 1:
            z0_top2 = sorted_logits[:, 1]
            z0_gap = z0_top1 - z0_top2
            top1_exp_idx = sorted_idx[:, 0]
            top2_exp_idx = sorted_idx[:, 1]
            dM_top1 = mahalanobis.gather(1, top1_exp_idx.unsqueeze(1)).squeeze(1)
            dM_top2 = mahalanobis.gather(1, top2_exp_idx.unsqueeze(1)).squeeze(1)
        else:
            z0_top2 = torch.zeros_like(z0_top1)
            z0_gap = torch.zeros_like(z0_top1)
            top1_exp_idx = sorted_idx[:, 0]
            dM_top1 = mahalanobis.gather(1, top1_exp_idx.unsqueeze(1)).squeeze(1)
            dM_top2 = torch.zeros_like(dM_top1)

        gamma = self.reliability_gate(u, z0_top1, z0_gap, dM_top1, dM_top2)  # (B,)

        # ── 5. Residual scores ─────────────────────────────────────────────
        if self.residual_scorer is not None and len(self._expert_ids) > 0:
            delta = self._residual_scores(H, posteriors, u)  # (B, E)
        else:
            delta = torch.zeros_like(anchor_logits)

        # ── 6. Final posterior ─────────────────────────────────────────────
        gate = beta * gamma  # (B,)
        final_logits = anchor_logits + gate.unsqueeze(1) * delta
        final_posteriors = F.softmax(final_logits, dim=-1)

        # ── 7. Hard routing ────────────────────────────────────────────────
        preds = final_posteriors.argmax(dim=-1)  # (B,)

        if return_all:
            metrics = {
                "u": u,
                "beta": beta,
                "gamma": gamma,
                "delta": delta,
                "anchor_logits": anchor_logits,
                "final_logits": final_logits,
                "posteriors": posteriors,
                "final_posteriors": final_posteriors,
                "mahalanobis": mahalanobis,
                "gate": gate,
            }
            return preds, final_posteriors, metrics
        return preds

    def route(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        NumPy interface for inference.

        Args:
            H: (B, d) or (d,) embeddings

        Returns:
            (pred_expert_ids, dists)
            Note: dists is final posteriors here (for compatibility)
        """
        if H.ndim == 1:
            H = H.reshape(1, -1)
        if isinstance(H, torch.Tensor):
            H_t = H.float().to(self.dev)
        else:
            H_t = torch.from_numpy(H.astype(np.float32)).to(self.dev)
        preds_t, posteriors_t, _ = self.forward(H_t, return_all=True)
        preds = preds_t.detach().cpu().numpy()
        dists = posteriors_t.detach().float().cpu().numpy()  # use posterior as "distance" (higher = closer)
        # Map predicted slot index back to expert_id
        expert_ids = np.array([self._expert_ids[p] for p in preds])
        return expert_ids, dists

    def route_debug(self, H: np.ndarray) -> dict:
        """Detailed routing info for debugging."""
        if H.ndim == 1:
            H = H.reshape(1, -1)
        if isinstance(H, torch.Tensor):
            H_t = H.float().to(self.dev)
        else:
            H_t = torch.from_numpy(H.astype(np.float32)).to(self.dev)
        preds_t, posteriors_t, metrics = self.forward(H_t, return_all=True)

        preds = preds_t.detach().cpu().numpy()
        posteriors = posteriors_t.detach().float().cpu().numpy()
        anchor_p = metrics["posteriors"].detach().float().cpu().numpy()
        u = metrics["u"].detach().float().cpu().numpy()
        beta = metrics["beta"].detach().float().cpu().numpy()
        gamma = metrics["gamma"].detach().float().cpu().numpy()
        gate = metrics["gate"].detach().float().cpu().numpy()
        anchor_logits = metrics["anchor_logits"].detach().float().cpu().numpy()
        final_logits = metrics["final_logits"].detach().float().cpu().numpy()

        # Per-sample details
        n_tasks = len(self._expert_ids)
        task_id_list = self._expert_ids

        best_idx = preds
        best_p = posteriors[np.arange(len(preds)), best_idx]

        sorted_p = np.sort(posteriors, axis=1)[:, ::-1]
        second_p = sorted_p[:, 1] if sorted_p.shape[1] > 1 else np.zeros_like(best_p)
        conf = (best_p - second_p) / (best_p + 1e-10)

        slot_idxs = [int(preds[i]) for i in range(len(preds))]

        return {
            "task_ids": np.array([self._expert_ids[p] for p in preds]),
            "dists": posteriors,
            "posteriors": posteriors,
            "anchor_posteriors": anchor_p,
            "nearest_task": np.array([self._expert_ids[p] for p in preds]),
            "best_dist": best_p,
            "second_dist": second_p,
            "confidence_ratio": conf,
            "n_tasks": n_tasks,
            "task_id_list": task_id_list,
            "slot_idxs": slot_idxs,
            "uncertainty": u.tolist() if hasattr(u, "tolist") else list(u),
            "beta": beta.tolist() if hasattr(beta, "tolist") else list(beta),
            "gamma": gamma.tolist() if hasattr(gamma, "tolist") else list(gamma),
            "gate": gate.tolist() if hasattr(gate, "tolist") else list(gate),
            "anchor_logits": anchor_logits.tolist() if hasattr(anchor_logits, "tolist") else list(anchor_logits),
            "final_logits": final_logits.tolist() if hasattr(final_logits, "tolist") else list(final_logits),
        }

    # ─── Residual training ───────────────────────────────────────────────────

    def optimize_residual(
        self,
        h_current: Optional[np.ndarray] = None,
        current_task_id: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Train residual scorer and reliability gate after each task.

        Uses:
          - Real embeddings from current task (h_current) for CE loss
          - Pseudo-samples from previous tasks for anchor + boundary losses

        Args:
            h_current: (N, d) embeddings for current task (can be None for task 0)
            current_task_id: task id string for current task

        Returns:
            Dict of training metrics
        """
        if len(self._expert_ids) == 0:
            return {}

        optimizer = torch.optim.AdamW(
            list(self.residual_scorer.parameters())
            + list(self.reliability_gate.parameters()),
            lr=self.residual_lr,
            weight_decay=1e-4,
        )

        metrics = {}
        confident = []
        boundary = []

        # The trainer reseeds the router per task via ``router.rng = ...``; the
        # synthesizer holds its own generator, so bind it here or that reseed
        # would be a silent no-op and every task would resample identically.
        self.boundary_synth.rng = self.rng

        # Generate pseudo-samples from previous tasks
        prev_experts = [e for e in self._expert_ids if e != str(current_task_id)]
        if prev_experts:
            confident = self.boundary_synth.generate_confident_samples(
                self._stats, prev_experts
            )
        # Boundary synthesis should include the current expert after its
        # statistics are added; otherwise the residual never sees synthetic
        # old/current ambiguity regions.
        if len(self._expert_ids) > 1:
            boundary = self.boundary_synth.generate_boundary_samples(
                self._stats, list(self._expert_ids)
            )

        # If no pseudo-samples and no current embeddings, skip
        if h_current is None and not confident and not boundary:
            return {}

        # Build training batches.  Boundary samples carry soft targets; current
        # and confident-anchor samples carry one-hot targets.
        h_all = []
        targets_all = []
        confident_flags = []
        boundary_flags = []
        E = len(self._expert_ids)

        # Real current-task embeddings
        if h_current is not None:
            h_all.append(h_current)
            label_idx = (
                self._expert_ids.index(str(current_task_id))
                if str(current_task_id) in self._expert_ids else 0
            )
            targets = np.zeros((len(h_current), E), dtype=np.float32)
            targets[:, label_idx] = 1.0
            targets_all.append(targets)
            confident_flags.append(np.zeros(len(h_current), dtype=bool))
            boundary_flags.append(np.zeros(len(h_current), dtype=bool))

        # Pseudo-confident samples
        for emb, eid in confident:
            if isinstance(emb, tuple):
                emb = emb[0]
            if len(emb.shape) == 1:
                emb = emb.reshape(1, -1)
            h_all.append(emb)
            label_idx = (
                self._expert_ids.index(str(eid))
                if str(eid) in self._expert_ids else 0
            )
            targets = np.zeros((len(emb), E), dtype=np.float32)
            targets[:, label_idx] = 1.0
            targets_all.append(targets)
            confident_flags.append(np.ones(len(emb), dtype=bool))
            boundary_flags.append(np.zeros(len(emb), dtype=bool))

        # Pseudo-boundary samples
        for emb, e_i, e_j, q_i in boundary:
            if len(emb.shape) == 1:
                emb = emb.reshape(1, -1)
            h_all.append(emb)
            targets = np.zeros((len(emb), E), dtype=np.float32)
            idx_i = self._expert_ids.index(str(e_i)) if str(e_i) in self._expert_ids else 0
            idx_j = self._expert_ids.index(str(e_j)) if str(e_j) in self._expert_ids else idx_i
            targets[:, idx_i] = float(q_i)
            targets[:, idx_j] = 1.0 - float(q_i)
            targets_all.append(targets)
            confident_flags.append(np.zeros(len(emb), dtype=bool))
            boundary_flags.append(np.ones(len(emb), dtype=bool))

        if not h_all:
            return {}

        H_all = np.concatenate(h_all, axis=0)
        targets_all = np.concatenate(targets_all, axis=0)
        confident_flags = np.concatenate(confident_flags, axis=0)
        boundary_flags = np.concatenate(boundary_flags, axis=0)

        # Shuffle with the router's own seeded generator (the legacy global
        # np.random state is shared process-wide and is not reseeded per task).
        perm = self.rng.permutation(len(H_all))
        H_all = H_all[perm]
        targets_all = targets_all[perm]
        confident_flags = confident_flags[perm]
        boundary_flags = boundary_flags[perm]

        # Training loop
        total_loss = 0.0
        total_ce = 0.0
        total_anchor = 0.0
        total_boundary = 0.0
        n_batches = 0

        batch_size = min(64, len(H_all))
        n_epochs = self.residual_epochs if h_current is not None else max(1, self.residual_epochs // 2)

        # Detect model dtype (could be bfloat16 when --bf16 is used)
        model_dtype = next(self.residual_scorer.parameters()).dtype

        for epoch in range(n_epochs):
            for start in range(0, len(H_all), batch_size):
                end = min(start + batch_size, len(H_all))
                H_batch = torch.from_numpy(H_all[start:end].astype(np.float32)).to(self.dev).to(model_dtype)
                targets_batch = torch.from_numpy(targets_all[start:end]).to(self.dev).to(model_dtype)
                confident_mask_batch = torch.from_numpy(confident_flags[start:end]).to(self.dev)
                boundary_mask_batch = torch.from_numpy(boundary_flags[start:end]).to(self.dev)

                optimizer.zero_grad()

                # Forward
                anchor_logits, posteriors, mahal = self._anchor_logits(H_batch)
                u = self._compute_uncertainty(posteriors)
                beta = base_beta(u, self.beta_min, self.tau, self.gate_a)

                # Reliability gate features
                sorted_logits, sorted_idx = anchor_logits.sort(dim=-1, descending=True)
                z0_top1 = sorted_logits[:, 0]
                if sorted_logits.shape[1] > 1:
                    z0_top2 = sorted_logits[:, 1]
                    z0_gap = z0_top1 - z0_top2
                    top1_exp_idx = sorted_idx[:, 0]
                    top2_exp_idx = sorted_idx[:, 1]
                    dM_top1 = mahal.gather(1, top1_exp_idx.unsqueeze(1)).squeeze(1)
                    dM_top2 = mahal.gather(1, top2_exp_idx.unsqueeze(1)).squeeze(1)
                else:
                    z0_top2 = torch.zeros_like(z0_top1)
                    z0_gap = torch.zeros_like(z0_top1)
                    top1_exp_idx = sorted_idx[:, 0]
                    dM_top1 = mahal.gather(1, top1_exp_idx.unsqueeze(1)).squeeze(1)
                    dM_top2 = torch.zeros_like(dM_top1)

                gamma = self.reliability_gate(
                    u.to(model_dtype), 
                    z0_top1.to(model_dtype), 
                    z0_gap.to(model_dtype), 
                    dM_top1.to(model_dtype), 
                    dM_top2.to(model_dtype)
                )
                gate = beta * gamma

                # Residual correction
                delta = self._residual_scores(H_batch, posteriors, u)
                final_logits = anchor_logits + gate.unsqueeze(1) * delta

                log_final = F.log_softmax(final_logits, dim=-1)

                # Supervised loss on real current samples and confident pseudo-samples.
                ce_mask = ~boundary_mask_batch
                if ce_mask.sum() > 0:
                    loss_ce = -(
                        targets_batch[ce_mask] * log_final[ce_mask]
                    ).sum(dim=-1).mean()
                else:
                    loss_ce = torch.tensor(0.0, device=self.dev)

                # Anchor preservation loss (on pseudo-confident samples)
                loss_anchor = torch.tensor(0.0, device=self.dev)
                if confident and self.lambda_anchor > 0:
                    # Compute KL(anchor || final) on confident pseudo-samples
                    # Only on samples that are confident (top-1 anchor matches expert)
                    hard_targets = targets_batch.argmax(dim=-1)
                    confident_mask = confident_mask_batch & (posteriors.argmax(dim=-1) == hard_targets)
                    if confident_mask.sum() > 0:
                        p0 = posteriors[confident_mask]
                        p0_stop = p0.detach()
                        loss_anchor = self.lambda_anchor * F.kl_div(
                            log_final[confident_mask], p0_stop, reduction="batchmean"
                        )

                # Boundary loss: soft-label KL on synthetic boundary samples.
                loss_boundary = torch.tensor(0.0, device=self.dev)
                if boundary_mask_batch.sum() > 0 and self.eta_boundary > 0:
                    target_boundary = targets_batch[boundary_mask_batch].detach()
                    loss_boundary = F.kl_div(
                        log_final[boundary_mask_batch],
                        target_boundary,
                        reduction="batchmean",
                    )

                loss = loss_ce + loss_anchor + self.eta_boundary * loss_boundary
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.residual_scorer.parameters())
                    + list(self.reliability_gate.parameters()),
                    1.0,
                )
                optimizer.step()

                total_loss += loss.item()
                total_ce += loss_ce.item()
                total_anchor += loss_anchor.item()
                total_boundary += loss_boundary.item()
                n_batches += 1

        metrics = {
            "residual_loss": total_loss / max(n_batches, 1),
            "residual_ce": total_ce / max(n_batches, 1),
            "residual_anchor": total_anchor / max(n_batches, 1),
            "residual_boundary": total_boundary / max(n_batches, 1),
        }
        return metrics

    # ─── Save / Load ─────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save legacy residual-router state."""
        os.makedirs(path, exist_ok=True)

        # Save mixture statistics
        stats_data = {}
        for eid, mix in self._stats.items():
            stats_data[eid] = mix.to_dict()

        np.savez_compressed(
            os.path.join(path, "sepia_stats.npz"),
            stats_data=stats_data,
            shrinkage=self.shrinkage,
            K=self.K,
            expert_ids=self._expert_ids,
        )

        # Save shared residual scorer weights
        torch.save(
            self.residual_scorer.state_dict(),
            os.path.join(path, "residual_scorer.pt"),
        )

        # Save reliability gate
        torch.save(
            self.reliability_gate.state_dict(),
            os.path.join(path, "reliability_gate.pt"),
        )

    def load(self, path: str) -> None:
        """Load legacy residual-router state."""
        stats_path = os.path.join(path, "sepia_stats.npz")
        if not os.path.exists(stats_path):
            return

        data = np.load(stats_path, allow_pickle=True)
        files = set(data.files)
        shrinkage_value = data["shrinkage"] if "shrinkage" in files else "ridge"
        K_value = data["K"] if "K" in files else 3
        expert_ids_value = data["expert_ids"] if "expert_ids" in files else []

        self.shrinkage = str(shrinkage_value.item() if hasattr(shrinkage_value, "item") else shrinkage_value)
        if self.shrinkage not in {"ridge", "lw", "none"}:
            raise ValueError(
                f"Unsupported SEPIARouter checkpoint shrinkage {self.shrinkage!r}; "
                "ss_diag checkpoints belong to TBDPENRouter"
            )
        self.K = int(K_value.item() if hasattr(K_value, "item") else K_value)
        self._expert_ids = [str(eid) for eid in list(expert_ids_value)]

        # Load mixture statistics
        stats_dict = data["stats_data"].item()
        self._stats = {}
        for eid, sdata in stats_dict.items():
            self._stats[eid] = MixtureStatistics.from_dict(sdata, self.shrinkage)

        # Load shared residual scorer
        scorer_path = os.path.join(path, "residual_scorer.pt")
        if os.path.exists(scorer_path):
            scorer_state = torch.load(scorer_path, map_location="cpu", weights_only=True)
            self.residual_scorer.load_state_dict(scorer_state)

        # Load reliability gate
        gate_path = os.path.join(path, "reliability_gate.pt")
        if os.path.exists(gate_path):
            gate_state = torch.load(gate_path, map_location="cpu", weights_only=True)
            self.reliability_gate.load_state_dict(gate_state)

    @property
    def signatures(self) -> Dict[str, MixtureStatistics]:
        return self._stats

    @property
    def task_ids(self) -> List[str]:
        """Arrival-ordered task ids -- public read alias for ``self._expert_ids``.

        Mirrors :class:`TBDPENRouter` so a caller holding either router can use
        the same public name (``sgwi_srt_trainer`` builds both).  This class has
        no component overlap graph, so it deliberately has no ``topology``.
        """
        return self._expert_ids

    def summary(self) -> dict:
        return {
            "n_tasks": len(self._expert_ids),
            "task_ids": self._expert_ids,
            "K": self.K,
            "shrinkage": self.shrinkage,
        }
