"""
SigRoute router: distributional task signatures + dependence-corrected routing.

Implements main.tex "Distributional Task Signatures" and "Low-Rank
Dependence-Corrected Routing":

  * one signature C_t per task -- a K_t-component Student-t mixture over the
    frozen embedding space, each component storing count, mean, mixture mass and
    shrunken diagonal scale (Eq. 2);
  * the rank-zero statistical task score S_t (Eq. 3-4), a per-coordinate
    log-mixture density;
  * the low-rank Gaussian-copula correction that turns S_t into the
    dependence-corrected routing score S^(r)_t (Eq. 5-8), evaluated in closed
    form -- no learned router parameters, no replay, no synthetic samples.

Routing is argmax_u S^(r)_u over the observed tasks, and one frozen expert is
activated ("Sequential Procedure").

The class name and public method names (``TBDPENRouter``, ``add_task``,
``route``, ``route_debug``, ``optimize_residual``, ``save``, ``load``) are frozen
interface: 23 importers plus every on-disk checkpoint depend on them.  The
learned residual energy head reached through ``optimize_residual`` /
``router_mode='full'`` is an abandoned variant kept for the ablation only; it is
NOT part of the method described in the paper.  ``router_mode`` therefore
defaults to ``'copula'`` (main.tex:196-197, :265-267, and main.tex:464 "No
router-training step exists"); every other mode must be requested explicitly.
``route_debug()["anchor_logits"]`` is the fixed rank-zero score S_t of
main.tex:248-251 Eq. (3)-(4) in EVERY mode -- main.tex:369-371 -- while
``final_logits`` is what the active mode actually routes with.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from sklearn.cluster import KMeans
except Exception:  # pragma: no cover
    KMeans = None

# ── Đợt 5 (REFACTOR_PLAN §2.1b): the free functions and the component class
# moved to src/sigroute/{signature,copula}/.  They are re-imported here so this
# module keeps exactly the public surface its 22 importers already use
# (tests/test_tbdpen_router_regressions.py imports _shrink_diag_np from here,
# run_asa_routing_pilot.py:36 imports _student_logpdf_diag_torch from here).
from src.sigroute.copula.factor import (
    CopulaFactor,
    fit_factor as _copula_fit_factor,
)
from src.sigroute.copula.gaussianize import student_latent as _copula_student_latent
from src.sigroute.signature.component import (
    BayesianPrototypeComponent,
    bhattacharyya_diag as _bhattacharyya_diag_shared,
)
from src.sigroute.signature.partition import (
    _fallback_kmeans_labels,
    _normalize_partition_mode,
    _random_balanced_labels,
)
from src.sigroute.signature.scoring import (
    _normalize_score_dist,
    _student_logpdf_diag_np,
    _student_logpdf_diag_torch,
    component_raw_logpdf as _copula_raw_logpdf,
    logsumexp_rows as _copula_logsumexp,
)
from src.sigroute.signature.shrinkage import _shrink_diag_np, _ss_diag_intensity_np


HAS_CUDA = torch.cuda.is_available()
DEVICE_DEFAULT = "cuda" if HAS_CUDA else "cpu"


TILT_OBJECTIVES = {
    "proper_logistic",
    "observed_only",
    "stability_only",
    "no_trust_region",
    "full",
}


def _normalize_router_mode(mode: str) -> str:
    mode = str(mode).strip().lower().replace("-", "_")
    if mode not in {"score", "residual", "full", "tilt", "copula"}:
        raise ValueError(
            f"router_mode must be score|residual|full|tilt|copula, got {mode!r}"
        )
    return mode


def _normalize_tilt_objective(value: str | None) -> str:
    value = str(value or "none").strip().lower().replace("-", "_")
    if value != "none" and value not in TILT_OBJECTIVES:
        raise ValueError(
            f"tilt_objective must be none or one of {sorted(TILT_OBJECTIVES)}, got {value!r}"
        )
    return value


def set_score_dist(dist: str) -> None:
    """Deprecated compatibility validator.

    Scoring distribution used to be process-global. Routers now own this state so
    constructing or loading one router cannot alter another router's predictions.
    """
    _normalize_score_dist(dist)


VARIANCE_FLOOR = 1e-8


class BayesianPrototypeStatistics:
    """Class/task statistics: one or more Bayesian prototype components."""

    def __init__(
        self,
        task_id: Union[int, str],
        shrinkage: str = "ss_diag",
        til_degradation: bool = True,
        alpha: float = 1.0,
    ):
        self.task_id = task_id
        self.shrinkage = shrinkage
        self.til_degradation = bool(til_degradation)
        self.alpha = float(alpha)
        self.components: List[BayesianPrototypeComponent] = []
        self.n_total = 0

    def fit(
        self,
        embeddings: np.ndarray,
        K: int = 1,
        min_samples_per_cluster: int = 5,
        partition_mode: str = "kmeans",
        partition_seed: int = 42,
        copula_rank: int = 0,
        copula_pit_eps: float = 1e-7,
    ) -> None:
        X = np.asarray(embeddings, dtype=np.float64)
        N, d = X.shape
        partition_mode = _normalize_partition_mode(partition_mode)
        if self.til_degradation:
            K_eff = 1
        else:
            K_eff = min(max(int(K), 1), max(N // min_samples_per_cluster, 1))

        if K_eff == 1:
            labels = np.zeros(N, dtype=np.int64)
        elif partition_mode == "random_balanced":
            labels = _random_balanced_labels(N, K_eff, seed=int(partition_seed))
        elif KMeans is not None:
            labels = KMeans(
                n_clusters=K_eff,
                random_state=int(partition_seed),
                n_init=10,
            ).fit_predict(X)
        else:
            labels = _fallback_kmeans_labels(X, K_eff, seed=int(partition_seed))

        self.components.clear()
        self.n_total = 0
        if N > 1:
            task_isotropic_var = float(X.var(axis=0, ddof=1).mean())
        else:
            task_isotropic_var = 0.0
        for k in range(K_eff):
            mask = labels == k
            n_k = int(mask.sum())
            if n_k < 1:
                continue
            X_k = X[mask]
            mu = X_k.mean(axis=0)
            if n_k > 1:
                var = X_k.var(axis=0, ddof=1)
            else:
                # A singleton has no empirical variance.  Use the task-level
                # isotropic variance when available; the post-shrink floor is
                # the final fallback for a singleton task.
                var = np.full(d, task_isotropic_var, dtype=np.float64)
            comp = BayesianPrototypeComponent(
                mu=mu,
                var=var,
                n=n_k,
                pi=n_k / max(N, 1),
                component_id=k,
                shrinkage=self.shrinkage,
                samples=X_k,
            )
            if copula_rank > 0:
                # Fit the low-rank copula factor from THIS component's own
                # training rows (X_k), exactly once, then discard the rows.
                # A failed fit is propagated (paper policy: "rejected rather than
                # silently fitted"), never silently downgraded to rank 0.
                g_k = _copula_student_latent(X_k, comp, copula_pit_eps)
                comp.copula_factor = _copula_fit_factor(g_k, copula_rank, d)
            self.components.append(comp)
            self.n_total += n_k

    def expert_logit(self, h: np.ndarray, score_dist: str = "student_t") -> float:
        if not self.components:
            return -1e9
        # Temper-after-mixture: S = (1/d) * LSE_m(e_m) over raw mixture energies,
        # i.e. the dimension-normalized log-density of the stored mixture, so
        # argmax over tasks = Bayes rule under equal task priors.
        logits = np.array(
            [comp.log_predictive(h, score_dist=score_dist) for comp in self.components],
            dtype=np.float64,
        )
        m = float(logits.max())
        lse = float(m + np.log(np.exp(logits - m).sum()))
        return lse / self.components[0].mu.size

    def mahalanobis(self, h: np.ndarray, comp_idx: int) -> float:
        return self.components[comp_idx].mahalanobis(h)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "shrinkage": self.shrinkage,
            "til_degradation": self.til_degradation,
            "alpha": self.alpha,
            "n_total": self.n_total,
            "components": [c.to_dict() for c in self.components],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BayesianPrototypeStatistics":
        obj = cls(
            task_id=data["task_id"],
            shrinkage=str(data.get("shrinkage", "ridge")),
            til_degradation=bool(data.get("til_degradation", True)),
            alpha=float(data.get("alpha", 1.0)),
        )
        obj.components = [BayesianPrototypeComponent.from_dict(c) for c in data["components"]]
        obj.n_total = int(data.get("n_total", sum(c.n for c in obj.components)))
        return obj


class TopologicalEnergyScorer(nn.Module):
    """Residual energy network initialized to zero at the statistical score."""

    def __init__(self, d: int, hidden_dim: int = 128, proj_dim: int = 96, dropout: float = 0.1):
        super().__init__()
        self.diff_proj = nn.Linear(d, proj_dim, bias=False)
        self.white_proj = nn.Linear(d, proj_dim, bias=False)
        scalar_dim = 8
        self.mlp = nn.Sequential(
            nn.Linear(2 * proj_dim + scalar_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Start from pure Bayesian predictive logits; training learns corrections.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, diff: torch.Tensor, white_diff: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.diff_proj(diff), self.white_proj(white_diff), scalars], dim=-1)
        return self.mlp(feat).squeeze(-1)


class TaskLocalTiltHead(nn.Module):
    """A normalized linear scalar tilt for one immutable task node.

    The statistical router supplies all features.  There is no raw-embedding
    residual MLP and no graph feature input.  Zero initialization makes a newly
    added node exactly identical to the statistical K=5 router before fitting.
    """

    feature_dim = 2

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(self.feature_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer("feature_mean", torch.zeros(self.feature_dim))
        self.register_buffer("feature_scale", torch.ones(self.feature_dim))

    @torch.no_grad()
    def fit_normalizer(self, features: torch.Tensor) -> None:
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"tilt features must be (n,{self.feature_dim}), got {tuple(features.shape)}"
            )
        self.feature_mean.copy_(features.mean(dim=0).to(self.feature_mean))
        scale = features.std(dim=0, unbiased=False).clamp_min(1e-6)
        self.feature_scale.copy_(scale.to(self.feature_scale))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = (features - self.feature_mean) / self.feature_scale
        return self.linear(normalized).squeeze(-1)


class TBDPENRouter(nn.Module):
    """
    SigRoute router: Student-t signature mixtures + low-rank copula correction.

    API-compatible with the legacy residual router
    (:class:`src.sigroute.router.legacy_sepia.SEPIARouter`):
        add_task, route, route_debug, optimize_residual, save, load, signatures.
    """

    def __init__(
        self,
        d: int,
        K: int = 1,
        shrinkage: str = "ss_diag",
        til_degradation: bool = True,
        topology_k: int = 4,
        boundary_thresh: float = 0.8,
        boundary_condition_max: float = 1e6,
        residual_hidden: int = 128,
        residual_lr: float = 1e-3,
        residual_epochs: int = 5,
        n_confident: int = 50,
        n_boundary: int = 100,
        eta_boundary: float = 0.5,
        lambda_anchor: float = 0.0,
        residual_scale: float = 1.0,
        device: Optional[str] = None,
        score_dist: str = "student_t",
        # main.tex:196-197 and :265-267 describe the low-rank Gaussian-copula
        # router as THE method, and main.tex:464 states "No router-training step
        # exists".  'full' trains a residual energy head, so it cannot be the
        # default; it stays reachable only as an explicit ablation opt-in.
        router_mode: str = "copula",
        deterministic_inference: bool = False,
        partition_mode: str = "kmeans",
        partition_seed: int = 42,
        tilt_objective: str = "none",
        tilt_lr: float = 5e-3,
        tilt_epochs: int = 50,
        tilt_tau: float = 1.0,
        tilt_lambda: float = 1.0,
        tilt_weight_decay: float = 1e-4,
        copula_rank: int = 8,
        copula_pit_eps: float = 1e-7,
        **kwargs,
    ):
        super().__init__()
        self.d = int(d)
        self.K = int(K)
        # Ablation switches (E3a/E3b). router_mode: 'score' = pure statistical S_c
        # (no residual); 'residual' = residual MLP but topology features zeroed
        # (no graph); 'full' = everything. score_dist: student_t | gaussian.
        # 'copula' is the paper's method (main.tex:196-197, :265-267) and the
        # DEFAULT; 'score'/'residual'/'full'/'tilt' are ablation opt-ins only.
        self.score_dist = _normalize_score_dist(score_dist)
        self.router_mode = _normalize_router_mode(router_mode)
        self.tilt_objective = _normalize_tilt_objective(tilt_objective)
        if self.router_mode == "tilt" and self.tilt_objective == "none":
            raise ValueError("router_mode='tilt' requires a named tilt_objective")
        if self.router_mode != "tilt" and self.tilt_objective != "none":
            raise ValueError("tilt_objective is only valid with router_mode='tilt'")
        self.shrinkage = shrinkage
        self.til_degradation = bool(til_degradation)
        self.topology_k = int(topology_k)
        self.boundary_thresh = float(boundary_thresh)
        self.boundary_condition_max = float(boundary_condition_max)
        self.residual_lr = float(residual_lr)
        self.residual_epochs = int(residual_epochs)
        self.n_confident = int(n_confident)
        self.n_boundary = int(n_boundary)
        self.eta_boundary = float(eta_boundary)
        self.lambda_anchor = float(lambda_anchor)
        # router_mode='score' => no residual correction (pure geometric S_c)
        self.residual_scale = (
            float(residual_scale) if self.router_mode in {"residual", "full"} else 0.0
        )
        self._device_str = device or DEVICE_DEFAULT
        # Opt-in so existing non-ablation pipelines keep their historical
        # behavior.  The official T5 ablation launcher enables this for every
        # row (including Full), making routing independent of Dropout/RNG.
        self.deterministic_inference = bool(deterministic_inference)
        # Optional capacity control.  KMeans remains the historical/default
        # behavior; random-balanced must be requested explicitly.
        self.partition_mode = _normalize_partition_mode(partition_mode)
        self.partition_seed = int(partition_seed)
        self.tilt_lr = float(tilt_lr)
        self.tilt_epochs = int(tilt_epochs)
        self.tilt_tau = float(tilt_tau)
        self.tilt_lambda = float(tilt_lambda)
        self.tilt_weight_decay = float(tilt_weight_decay)
        # SigRoute closed-form copula router (router_mode='copula'): one globally
        # fixed requested rank, no trained parameters, no synthetic samples.
        self.copula_rank = int(copula_rank)
        self.copula_pit_eps = float(copula_pit_eps)
        if self.tilt_lr <= 0 or self.tilt_epochs <= 0:
            raise ValueError("tilt_lr and tilt_epochs must be positive")
        if min(self.tilt_tau, self.tilt_lambda, self.tilt_weight_decay) < 0:
            raise ValueError("tilt_tau, tilt_lambda and tilt_weight_decay must be non-negative")

        self._stats: Dict[str, BayesianPrototypeStatistics] = {}
        self._expert_ids: List[str] = []
        self._graph: Dict[Tuple[str, int], List[Tuple[Tuple[str, int], float]]] = {}
        self._topology_summary: Dict[Tuple[str, int], Tuple[float, float, float]] = {}
        self.energy_scorer = TopologicalEnergyScorer(d=d, hidden_dim=residual_hidden)
        self.tilt_heads = nn.ModuleList()
        # Keep every stochastic router operation on the same explicit seed as
        # the component partition.  The historical/default value remains 42,
        # while a caller can now obtain a genuinely independent router run by
        # changing ``partition_seed``.
        self.rng = np.random.default_rng(self.partition_seed)
        self.to(torch.device(self._device_str))

    @property
    def dev(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device(self._device_str)

    @property
    def device(self) -> str:
        return str(self.dev)

    @property
    def signatures(self) -> Dict[str, BayesianPrototypeStatistics]:
        return self._stats

    @property
    def task_ids(self) -> List[str]:
        """Arrival-ordered task ids, one per registered signature.

        Public read alias for ``self._expert_ids``; the field itself is kept
        (REFACTOR_PLAN §3.4a rejected renaming it, because ``route_debug()``
        already publishes a DIFFERENT quantity under the key ``"task_ids"`` --
        the per-row predicted task -- and a field of the same name would be a
        silent read-the-wrong-thing trap).  Nothing assigns through this name.
        """
        return self._expert_ids

    @property
    def topology(self) -> Dict[Tuple[str, int], List[Tuple[Tuple[str, int], float]]]:
        """Component overlap graph: (task_id, component) -> [(neighbour, w)].

        Public read alias for ``self._graph``.  The field is kept alive because
        ``_rebuild_graph`` rebinds it wholesale and several cross-module readers
        still reach for the old name through ``getattr(..., "_graph", {})``,
        whose ``{}`` default is the silent-off mode of R-5.
        """
        return self._graph

    def add_task(self, task_id: Union[int, str], h_train: np.ndarray) -> BayesianPrototypeStatistics:
        stats = BayesianPrototypeStatistics(
            task_id=task_id,
            shrinkage=self.shrinkage,
            til_degradation=self.til_degradation,
            alpha=0.0 if self.til_degradation else 1.0,
        )
        stats.fit(
            h_train,
            K=self.K,
            partition_mode=self.partition_mode,
            partition_seed=self.partition_seed,
            copula_rank=(self.copula_rank if self.router_mode == "copula" else 0),
            copula_pit_eps=self.copula_pit_eps,
        )
        self._stats[str(task_id)] = stats
        self._expert_ids = list(self._stats.keys())
        if self.router_mode == "tilt":
            self.tilt_heads.append(TaskLocalTiltHead().to(self.dev))
        self._rebuild_graph()
        return stats

    def _flat_components(self) -> List[Tuple[str, int, BayesianPrototypeComponent]]:
        out = []
        for eid in self._expert_ids:
            for idx, comp in enumerate(self._stats[eid].components):
                out.append((eid, idx, comp))
        return out

    @staticmethod
    def _bhattacharyya_diag(c1: BayesianPrototypeComponent, c2: BayesianPrototypeComponent) -> float:
        # Averaged by dimension to keep the threshold stable at d=4096. Defined
        # once, next to the component it reads, so that this graph and the
        # teacher-admissibility statistic g_ut cannot drift apart.
        return _bhattacharyya_diag_shared(c1, c2)

    def _rebuild_graph(self) -> None:
        comps = self._flat_components()
        self._graph = {(eid, k): [] for eid, k, _ in comps}
        if len(comps) <= 1:
            self._topology_summary = {key: (0.0, 0.0, 0.0) for key in self._graph}
            return

        distances: Dict[Tuple[str, int], List[Tuple[Tuple[str, int], float, float]]] = {
            (eid, k): [] for eid, k, _ in comps
        }
        for i, (eid_i, k_i, comp_i) in enumerate(comps):
            key_i = (eid_i, k_i)
            for j, (eid_j, k_j, comp_j) in enumerate(comps):
                if i == j:
                    continue
                d_b = self._bhattacharyya_diag(comp_i, comp_j)
                weight = math.exp(-d_b)
                distances[key_i].append(((eid_j, k_j), d_b, weight))

        for key, vals in distances.items():
            vals_sorted = sorted(vals, key=lambda item: item[1])
            selected = vals_sorted[: self.topology_k]
            selected += [item for item in vals_sorted[self.topology_k:] if item[1] < self.boundary_thresh]
            seen = set()
            for n_key, _, weight in selected:
                if n_key in seen:
                    continue
                seen.add(n_key)
                self._graph[key].append((n_key, float(weight)))

        # Symmetrize
        for key, neighs in list(self._graph.items()):
            for n_key, weight in neighs:
                if key not in [x[0] for x in self._graph.get(n_key, [])]:
                    self._graph.setdefault(n_key, []).append((key, weight))

        self._topology_summary = {}
        for key, neighs in self._graph.items():
            degree = float(len(neighs))
            max_overlap = max((w for _, w in neighs), default=0.0)
            cross_overlap = max((w for n_key, w in neighs if n_key[0] != key[0]), default=0.0)
            self._topology_summary[key] = (degree, max_overlap, cross_overlap)

    def _component_tensors(
        self,
        comp: BayesianPrototypeComponent,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_gpu_tensor_cache"):
            self._gpu_tensor_cache = {}
        cache_key = (id(comp), dtype, self.dev)
        if cache_key in self._gpu_tensor_cache:
            return self._gpu_tensor_cache[cache_key]

        mu = torch.from_numpy(comp.mu).to(self.dev).to(dtype)
        scale = torch.from_numpy(comp.scale_diag).to(self.dev).to(dtype)
        inv_sqrt = torch.rsqrt(scale.clamp_min(1e-8))
        res = (mu, scale, inv_sqrt)
        self._gpu_tensor_cache[cache_key] = res
        return res

    def _component_energy(
        self,
        H: torch.Tensor,
        eid: str,
        comp_idx: int,
        dtype: torch.dtype,
        batch_cache: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        comp = self._stats[eid].components[comp_idx]
        mu, scale, inv_sqrt = self._component_tensors(comp, dtype)
        diff = H - mu.unsqueeze(0)
        white_diff = diff * inv_sqrt.unsqueeze(0)
        
        comp_key = id(comp)
        if comp_key in batch_cache:
            logp = batch_cache[comp_key]
        else:
            logp = _student_logpdf_diag_torch(
                H,
                mu,
                scale,
                comp.df,
                average=True,
                score_dist=self.score_dist,
            )
            # temper-after-mixture: log(pi) scaled by 1/d alongside the likelihood.
            # main.tex:230 defines pi_{t,m}=n_{t,m}/N_t with n_{t,m}>=1, and
            # BayesianPrototypeComponent.__init__ additionally floors pi at 1e-12,
            # so log(pi) can never see a zero: the old `+ 1e-12` was not a
            # divide-by-zero guard, it was an unconditional bias on Eq. (3)
            # (main.tex:246-248 e = log pi + sum_k log t) worth up to
            # log(1 + 1e-12/pi) -- far above float noise for a small component.
            logp = logp + math.log(comp.pi) / float(H.shape[-1])
            batch_cache[comp_key] = logp

        uncert = torch.full_like(logp, float(np.log(comp.scale_diag + 1e-8).mean()))
        key = (eid, comp_idx)
        degree, max_overlap, cross_overlap = self._topology_summary.get(key, (0.0, 0.0, 0.0))
        if self.router_mode == "residual":
            # residual MLP on, but no topology/graph features (G2 ablation)
            degree = max_overlap = cross_overlap = 0.0

        # Boundary proximity from cross-class graph neighbors. The residual
        # ablation excludes every graph-derived feature.
        bprox = torch.zeros_like(logp)
        graph_neighs = self._graph.get(key, []) if self.router_mode == "full" else []
        for n_key, _ in graph_neighs:
            n_eid, n_idx = n_key
            if n_eid == eid:
                continue
            n_comp = self._stats[n_eid].components[n_idx]
            
            n_key_id = id(n_comp)
            if n_key_id in batch_cache:
                n_logp = batch_cache[n_key_id]
            else:
                n_mu, n_scale, _ = self._component_tensors(n_comp, dtype)
                n_logp = _student_logpdf_diag_torch(
                    H,
                    n_mu,
                    n_scale,
                    n_comp.df,
                    average=True,
                    score_dist=self.score_dist,
                )
                # main.tex:246-248 Eq. (3): log pi, unbiased (see above).
                n_logp = n_logp + math.log(n_comp.pi) / float(H.shape[-1])
                batch_cache[n_key_id] = n_logp
                
            bprox = torch.maximum(bprox, torch.sigmoid(n_logp - logp))

        scalars = torch.stack(
            [
                logp,
                uncert,
                bprox,
                torch.full_like(logp, math.log(comp.n + 1.0)),
                torch.full_like(logp, math.log(comp.pi)),
                torch.full_like(logp, degree),
                torch.full_like(logp, max_overlap),
                torch.full_like(logp, cross_overlap),
            ],
            dim=1,
        )
        residual = self.energy_scorer(diff, white_diff, scalars)
        energy = logp + self.residual_scale * residual
        mahal = (white_diff * white_diff).mean(dim=-1)
        return energy, logp, mahal

    def _tilt_features(
        self,
        base_logits: torch.Tensor,
        mahal: torch.Tensor,
    ) -> torch.Tensor:
        """Return task-local features whose old values cannot drift with new nodes."""

        return torch.stack([base_logits, mahal], dim=-1)

    def _apply_tilt_heads(
        self,
        base_logits: torch.Tensor,
        mahal: torch.Tensor,
    ) -> torch.Tensor:
        if self.router_mode != "tilt":
            return base_logits
        if len(self.tilt_heads) != len(self._expert_ids):
            raise RuntimeError(
                f"tilt head/task mismatch: {len(self.tilt_heads)} heads for "
                f"{len(self._expert_ids)} tasks"
            )
        features = self._tilt_features(base_logits, mahal)
        tilts = torch.stack(
            [head(features[:, idx, :]) for idx, head in enumerate(self.tilt_heads)],
            dim=1,
        )
        return base_logits + tilts

    def _anchor_logits_with_base(
        self,
        H: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (rank0_logits, final_logits, posteriors, mahalanobis).

        ``rank0_logits`` is always main.tex:248-251 Eq. (3)-(4) S_t -- the
        residual-free statistical score.  ``final_logits`` is whatever this
        router_mode actually routes with, so the routing decision is unchanged.
        """
        if H.device != self.dev:
            H = H.to(self.dev)
        dtype = next(self.energy_scorer.parameters()).dtype
        H = H.to(dtype)
        B = H.shape[0]
        E = len(self._expert_ids)
        if E == 0:
            logits = torch.empty(B, 0, device=self.dev, dtype=dtype)
            return logits, logits, logits, logits

        batch_cache = {}
        class_logits = []
        class_rank0 = []
        class_mahal = []
        for eid in self._expert_ids:
            comp_energies = []
            comp_evidence = []
            comp_mahals = []
            for c_idx, _ in enumerate(self._stats[eid].components):
                energy, logp, mahal = self._component_energy(H, eid, c_idx, dtype, batch_cache)
                comp_energies.append(energy)
                comp_evidence.append(logp)
                comp_mahals.append(mahal)
            comp_e = torch.stack(comp_energies, dim=1)
            comp_l = torch.stack(comp_evidence, dim=1)
            comp_m = torch.stack(comp_mahals, dim=1)
            # temper-after-mixture: S = (1/d) * LSE_m(d * ell_m)
            d_dim = float(H.shape[-1])
            class_logits.append(torch.logsumexp(comp_e * d_dim, dim=1) / d_dim)
            # main.tex:248-251 Eq. (3)-(4): the rank-zero statistical score
            # S_t(z) = (1/d) log sum_m exp(e_{t,m}(z)) is built from the stored
            # signature ALONE -- e_{t,m} = log pi_{t,m} + sum_k log t_nu.  It must
            # never carry the learned residual head, because main.tex:369-371
            # ("All geometric signals use the fixed rank-zero scores S_u") makes
            # S_u the quantity the competition gate and the directed-reclaim
            # controller consume.  ``comp_l`` is exactly e_{t,m}/d.
            class_rank0.append(torch.logsumexp(comp_l * d_dim, dim=1) / d_dim)
            class_mahal.append(comp_m.min(dim=1).values)

        # routed_logits = what this mode actually routes with (rank-zero score
        # plus residual_scale * residual for router_mode 'residual'/'full');
        # rank0_logits = the paper's S_t.  Keeping them separate is what makes
        # anchor_logits and final_logits distinguishable in route_debug().
        routed_logits = torch.stack(class_logits, dim=1)
        rank0_logits = torch.stack(class_rank0, dim=1)
        mahal = torch.stack(class_mahal, dim=1)
        final_logits = self._apply_tilt_heads(routed_logits, mahal)
        post = F.softmax(final_logits, dim=-1)
        return rank0_logits, final_logits, post, mahal

    def _anchor_logits(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, final_logits, post, mahal = self._anchor_logits_with_base(H)
        return final_logits, post, mahal

    def forward(self, H: torch.Tensor, return_all: bool = False):
        rank0_logits, logits, post, mahal = self._anchor_logits_with_base(H)
        preds = post.argmax(dim=-1)
        if return_all:
            sorted_p, _ = post.sort(dim=-1, descending=True)
            top1 = sorted_p[:, 0] if sorted_p.numel() else torch.zeros(H.shape[0], device=self.dev)
            top2 = sorted_p[:, 1] if sorted_p.shape[1] > 1 else torch.zeros_like(top1)
            u = 1.0 - (top1 - top2)
            metrics = {
                "u": u,
                "beta": torch.ones_like(u),
                "gamma": torch.ones_like(u),
                "gate": torch.ones_like(u),
                "delta": torch.zeros_like(logits),
                # main.tex:369-371: anchor_logits is the FIXED rank-zero score
                # S_u, residual-free in every router_mode.
                "anchor_logits": rank0_logits,
                "final_logits": logits,
                "posteriors": post,
                "final_posteriors": post,
                "mahalanobis": mahal,
            }
            return preds, post, metrics
        return preds

    def _copula_scores(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Closed-form routing scores (SigRoute copula router), numpy only.

        Returns (rank0, corrected), each (N, T) over stored tasks:
          * rank0     = factorized Student-t mixture score S_u (the "fixed
                        rank-zero score" the competition gate / geometry use);
          * corrected = dependence-corrected score S^(r) (the routing score).
        No trained parameters, no energy_scorer/tilt, no synthetic samples; each
        component uses its own frozen signature and its immutable copula factor.
        Byte-for-byte identical to run_copula_routing_pilot.py.
        """
        X = np.asarray(H, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n = X.shape[0]
        T = len(self._expert_ids)
        rank0 = np.full((n, T), -np.inf, dtype=np.float64)
        corrected = np.full((n, T), -np.inf, dtype=np.float64)
        eps = self.copula_pit_eps
        for ti, eid in enumerate(self._expert_ids):
            comps = self._stats[eid].components
            if not comps:
                continue
            d = int(comps[0].mu.size)
            e0 = np.empty((n, len(comps)), dtype=np.float64)
            er = np.empty((n, len(comps)), dtype=np.float64)
            for m, comp in enumerate(comps):
                raw = _copula_raw_logpdf(X, comp)
                e0[:, m] = raw
                factor = comp.copula_factor
                if factor is not None and factor.rank > 0:
                    er[:, m] = raw + factor.correction(_copula_student_latent(X, comp, eps))
                else:
                    er[:, m] = raw
            rank0[:, ti] = _copula_logsumexp(e0) / float(d)
            corrected[:, ti] = _copula_logsumexp(er) / float(d)
        return rank0, corrected

    @staticmethod
    def _copula_posteriors(scores: np.ndarray) -> np.ndarray:
        mx = scores.max(axis=1, keepdims=True)
        expv = np.exp(scores - mx)
        return (expv / expv.sum(axis=1, keepdims=True)).astype(np.float32)

    def route(self, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if H.ndim == 1:
            H = H.reshape(1, -1)
        if self.router_mode == "copula":
            _, corrected = self._copula_scores(H)
            preds = corrected.argmax(axis=1)
            post = self._copula_posteriors(corrected)
            return np.array([self._expert_ids[int(p)] for p in preds]), post
        if isinstance(H, torch.Tensor):
            H_t = H.float().to(self.dev)
        else:
            H_t = torch.from_numpy(np.asarray(H, dtype=np.float32)).to(self.dev)
        if self.deterministic_inference:
            was_training = self.training
            try:
                self.eval()
                with torch.no_grad():
                    preds_t, post_t, _ = self.forward(H_t, return_all=True)
            finally:
                self.train(was_training)
        else:
            preds_t, post_t, _ = self.forward(H_t, return_all=True)
        preds = preds_t.detach().cpu().numpy()
        post = post_t.detach().float().cpu().numpy()
        return np.array([self._expert_ids[p] for p in preds]), post

    def route_debug(self, H: np.ndarray) -> dict:
        if H.ndim == 1:
            H = H.reshape(1, -1)
        if self.router_mode == "copula":
            rank0, corrected = self._copula_scores(H)
            preds = corrected.argmax(axis=1)
            post = self._copula_posteriors(corrected)
            sorted_p = np.sort(post, axis=1)[:, ::-1]
            best = post[np.arange(len(preds)), preds]
            second = sorted_p[:, 1] if sorted_p.shape[1] > 1 else np.zeros_like(best)
            conf = (best - second) / (best + 1e-10)
            ids = np.array([self._expert_ids[int(p)] for p in preds])
            return {
                "task_ids": ids,
                "dists": post,
                "posteriors": post,
                "anchor_posteriors": post,
                "nearest_task": ids,
                "best_dist": best,
                "second_dist": second,
                "confidence_ratio": conf,
                "n_tasks": len(self._expert_ids),
                "task_id_list": list(self._expert_ids),
                "slot_idxs": [int(p) for p in preds],
                "uncertainty": (1.0 - (best - second)).tolist(),
                # anchor_logits = rank-0 statistical score S_u (competition gate /
                # geometry, per "geometric signals are computed from the fixed
                # rank-zero scores"); final_logits = corrected routing score S^(r).
                "anchor_logits": rank0.tolist(),
                "final_logits": corrected.tolist(),
            }
        if isinstance(H, torch.Tensor):
            H_t = H.float().to(self.dev)
        else:
            H_t = torch.from_numpy(np.asarray(H, dtype=np.float32)).to(self.dev)
        if self.deterministic_inference:
            was_training = self.training
            try:
                self.eval()
                with torch.no_grad():
                    preds_t, post_t, metrics = self.forward(H_t, return_all=True)
            finally:
                self.train(was_training)
        else:
            preds_t, post_t, metrics = self.forward(H_t, return_all=True)
        preds = preds_t.detach().cpu().numpy()
        post = post_t.detach().float().cpu().numpy()
        sorted_p = np.sort(post, axis=1)[:, ::-1]
        best = post[np.arange(len(preds)), preds]
        second = sorted_p[:, 1] if sorted_p.shape[1] > 1 else np.zeros_like(best)
        conf = (best - second) / (best + 1e-10)
        return {
            "task_ids": np.array([self._expert_ids[p] for p in preds]),
            "dists": post,
            "posteriors": post,
            "anchor_posteriors": post,
            "nearest_task": np.array([self._expert_ids[p] for p in preds]),
            "best_dist": best,
            "second_dist": second,
            "confidence_ratio": conf,
            "n_tasks": len(self._expert_ids),
            "task_id_list": list(self._expert_ids),
            "slot_idxs": [int(p) for p in preds],
            "uncertainty": metrics["u"].detach().float().cpu().tolist(),
            "anchor_logits": metrics["anchor_logits"].detach().float().cpu().tolist(),
            "final_logits": metrics["final_logits"].detach().float().cpu().tolist(),
        }

    def training_geometry(self, H: Union[np.ndarray, torch.Tensor], task_id: Union[int, str]) -> dict:
        """Return per-sample geometry features from already fitted signatures.

        This accessor does not fit signatures, rebuild topology, or train the
        residual scorer.  It exposes existing component statistics and topology
        summaries for downstream expert-training controllers.
        """
        eid = str(task_id)
        if eid not in self._stats:
            raise KeyError(f"T-BDPEN signature for task_id={eid!r} is not available")

        if isinstance(H, torch.Tensor):
            H_np = H.detach().float().cpu().numpy()
        else:
            H_np = np.asarray(H, dtype=np.float32)
        if H_np.ndim == 1:
            H_np = H_np.reshape(1, -1)

        stats = self._stats[eid]
        comps = stats.components
        if not comps:
            raise ValueError(f"T-BDPEN signature for task_id={eid!r} has no components")

        # Raw mixture energies e_m = sum_k log t + log(pi): softmax over these is
        # the TRUE mixture responsibility (temper-after-mixture convention).
        comp_logits = np.stack(
            [
                _student_logpdf_diag_np(
                    H_np,
                    comp.mu,
                    comp.scale_diag,
                    comp.df,
                    average=False,
                    score_dist=self.score_dist,
                )
                # main.tex:246-248 Eq. (3): e = log pi + sum_k log t, no epsilon.
                + math.log(comp.pi)
                for comp in comps
            ],
            axis=1,
        )
        comp_max = comp_logits.max(axis=1, keepdims=True)
        comp_exp = np.exp(comp_logits - comp_max)
        comp_post = comp_exp / np.maximum(comp_exp.sum(axis=1, keepdims=True), 1e-12)
        comp_ids = comp_post.argmax(axis=1).astype(np.int64)

        n = H_np.shape[0]
        # Tempered logit ell = e / d as the per-sample feature (O(1) scale).
        logp = (comp_logits[np.arange(n), comp_ids] / float(H_np.shape[1])).astype(np.float32)
        mahalanobis = np.zeros(n, dtype=np.float32)
        component_pi = np.zeros(n, dtype=np.float32)
        uncert = np.zeros(n, dtype=np.float32)
        bprox = np.zeros(n, dtype=np.float32)
        degree = np.zeros(n, dtype=np.float32)
        max_overlap = np.zeros(n, dtype=np.float32)
        cross_overlap = np.zeros(n, dtype=np.float32)

        denom = math.log(len(comps)) if len(comps) > 1 else 1.0
        component_entropy = (
            -(comp_post * np.log(np.maximum(comp_post, 1e-12))).sum(axis=1) / denom
            if len(comps) > 1
            else np.zeros(n, dtype=np.float64)
        ).astype(np.float32)

        for row_idx, comp_idx in enumerate(comp_ids):
            comp = comps[int(comp_idx)]
            z = H_np[row_idx].astype(np.float64, copy=False)
            mahalanobis[row_idx] = float(comp.mahalanobis(z))
            component_pi[row_idx] = float(comp.pi)
            uncert[row_idx] = float(np.log(comp.scale_diag + 1e-8).mean())
            topo_key = (eid, int(comp_idx))
            deg, max_ov, cross_ov = self._topology_summary.get(topo_key, (0.0, 0.0, 0.0))
            degree[row_idx] = float(deg)
            max_overlap[row_idx] = float(max_ov)
            cross_overlap[row_idx] = float(cross_ov)

        # c_i = sigm(max_{u<t} S_u(z_i) - S_t(z_i)), with S_u the task-level
        # mixture score of Eq. (4). Both sides are TASK scores, not component
        # scores, and the max runs over every previously observed task.
        #
        # This previously maxed over `self._graph[(t, m_i)]` -- the k-nearest
        # Bhattacharyya topology graph -- and compared the assigned COMPONENT's
        # logit rather than the task mixture. Neither the graph, topology_k nor
        # boundary_thresh appears anywhere in the paper, and restricting the max
        # to graph neighbours silently drops every competitor the graph did not
        # link, which is the same class of undeclared restriction as tau_g.
        def _task_scores(rows: np.ndarray, task_id: str) -> np.ndarray:
            comps_u = self._stats[task_id].components
            ev = np.stack(
                [
                    _student_logpdf_diag_np(
                        rows,
                        c.mu,
                        c.scale_diag,
                        c.df,
                        average=False,
                        score_dist=self.score_dist,
                    )
                    # main.tex:246-248 Eq. (3): e = log pi + sum_k log t.
                    + math.log(c.pi)
                    for c in comps_u
                ],
                axis=1,
            )
            top = ev.max(axis=1, keepdims=True)
            return (top[:, 0] + np.log(np.exp(ev - top).sum(axis=1))) / float(rows.shape[1])

        s_t = _task_scores(H_np, eid)
        others = [u for u in self._expert_ids if str(u) != eid and str(u) in self._stats]
        if others:
            s_old = np.stack([_task_scores(H_np, str(u)) for u in others], axis=1)
            delta = np.clip(s_old.max(axis=1) - s_t, -60.0, 60.0)
            bprox = (1.0 / (1.0 + np.exp(-delta))).astype(np.float32)
        else:
            # t = 1: no previous task exists, so c_i = 0 (supplementary App A.4).
            bprox = np.zeros(n, dtype=np.float32)

        task_posterior = np.ones(n, dtype=np.float32)
        if len(self._expert_ids) > 1:
            try:
                _, post = self.route(H_np)
                task_idx = self._expert_ids.index(eid)
                task_posterior = post[:, task_idx].astype(np.float32)
            except Exception:
                task_posterior = np.ones(n, dtype=np.float32)

        return {
            "logp": logp,
            "mahalanobis": mahalanobis,
            "component_id": comp_ids,
            "component_pi": component_pi,
            "component_entropy": component_entropy,
            "uncert": uncert,
            "bprox": bprox,
            "degree": degree,
            "max_overlap": max_overlap,
            "cross_overlap": cross_overlap,
            "task_posterior": task_posterior,
        }

    def _generate_confident_samples(self, current_task_id: Optional[str]) -> List[Tuple[np.ndarray, str]]:
        samples = []
        for eid in self._expert_ids:
            if str(eid) == str(current_task_id):
                continue
            for comp in self._stats[eid].components:
                H = comp.sample(
                    self.rng,
                    self.n_confident,
                    score_dist=self.score_dist,
                )
                for row in H:
                    samples.append((row, eid))
        return samples

    def _generate_boundary_samples(self) -> List[Tuple[np.ndarray, str, str, float]]:
        if self.router_mode != "full" or self.n_boundary <= 0:
            return []
        edges = []
        flat = {(eid, idx): comp for eid, idx, comp in self._flat_components()}
        for key, neighs in self._graph.items():
            for n_key, weight in neighs:
                if key[0] == n_key[0] or key > n_key:
                    continue
                edges.append((key, n_key, weight))
        edges.sort(key=lambda item: item[2], reverse=True)
        edges = edges[: max(1, min(len(edges), self.n_boundary))]
        out = []
        per_edge = max(1, self.n_boundary // max(len(edges), 1))
        for key_i, key_j, _ in edges:
            c_i = flat[key_i]
            c_j = flat[key_j]
            s_i = np.maximum(c_i.scale_diag, 1e-8)
            s_j = np.maximum(c_j.scale_diag, 1e-8)
            inv = 1.0 / s_i + 1.0 / s_j + 1e-6
            sigma_star = 1.0 / inv
            cond = float(sigma_star.max() / max(sigma_star.min(), 1e-12))
            if cond > self.boundary_condition_max:
                continue
            mu_star = sigma_star * (c_i.mu / s_i + c_j.mu / s_j)
            for _ in range(per_edge):
                z = mu_star + self.rng.standard_normal(mu_star.shape) * np.sqrt(sigma_star)
                # tempered logits: keeps the soft target genuinely soft (raw-scale
                # gaps grow with d and would saturate the sigmoid into hard labels)
                li = c_i.log_predictive(z, average=True, score_dist=self.score_dist)
                lj = c_j.log_predictive(z, average=True, score_dist=self.score_dist)
                q_i = 1.0 / (1.0 + math.exp(max(min(lj - li, 60.0), -60.0)))
                out.append((z, key_i[0], key_j[0], q_i))
        return out

    def optimize_residual(
        self,
        h_current: Optional[np.ndarray] = None,
        current_task_id: Optional[str] = None,
    ) -> Dict[str, float]:
        if len(self._expert_ids) == 0 or self.router_mode in ("score", "copula"):
            return {}

        h_all, targets_all, boundary_flags = [], [], []
        E = len(self._expert_ids)

        if h_current is not None and len(h_current) > 0:
            label_idx = self._expert_ids.index(str(current_task_id)) if str(current_task_id) in self._expert_ids else 0
            targets = np.zeros((len(h_current), E), dtype=np.float32)
            targets[:, label_idx] = 1.0
            h_all.append(np.asarray(h_current, dtype=np.float32))
            targets_all.append(targets)
            boundary_flags.append(np.zeros(len(h_current), dtype=bool))

        for emb, eid in self._generate_confident_samples(current_task_id):
            idx = self._expert_ids.index(str(eid)) if str(eid) in self._expert_ids else 0
            targets = np.zeros((1, E), dtype=np.float32)
            targets[:, idx] = 1.0
            h_all.append(emb.reshape(1, -1).astype(np.float32))
            targets_all.append(targets)
            boundary_flags.append(np.zeros(1, dtype=bool))

        for emb, e_i, e_j, q_i in self._generate_boundary_samples():
            idx_i = self._expert_ids.index(str(e_i)) if str(e_i) in self._expert_ids else 0
            idx_j = self._expert_ids.index(str(e_j)) if str(e_j) in self._expert_ids else idx_i
            targets = np.zeros((1, E), dtype=np.float32)
            targets[:, idx_i] = float(q_i)
            targets[:, idx_j] = 1.0 - float(q_i)
            h_all.append(emb.reshape(1, -1).astype(np.float32))
            targets_all.append(targets)
            boundary_flags.append(np.ones(1, dtype=bool))

        if not h_all:
            return {}

        H_all = np.concatenate(h_all, axis=0)
        T_all = np.concatenate(targets_all, axis=0)
        B_all = np.concatenate(boundary_flags, axis=0)
        perm = self.rng.permutation(len(H_all))
        H_all, T_all, B_all = H_all[perm], T_all[perm], B_all[perm]

        optimizer = torch.optim.AdamW(self.energy_scorer.parameters(), lr=self.residual_lr, weight_decay=1e-4)
        batch_size = min(64, len(H_all))
        n_epochs = max(1, self.residual_epochs)
        dtype = next(self.energy_scorer.parameters()).dtype
        total_loss = total_ce = total_bd = 0.0
        n_steps = 0

        for _ in range(n_epochs):
            for start in range(0, len(H_all), batch_size):
                end = min(start + batch_size, len(H_all))
                H = torch.from_numpy(H_all[start:end]).to(self.dev).to(dtype)
                targets = torch.from_numpy(T_all[start:end]).to(self.dev).to(dtype)
                is_boundary = torch.from_numpy(B_all[start:end]).to(self.dev)

                optimizer.zero_grad()
                logits, _, _ = self._anchor_logits(H)
                logp = F.log_softmax(logits, dim=-1)
                normal_mask = ~is_boundary
                loss_ce = torch.tensor(0.0, device=self.dev)
                if normal_mask.sum() > 0:
                    loss_ce = -(targets[normal_mask] * logp[normal_mask]).sum(dim=-1).mean()
                loss_bd = torch.tensor(0.0, device=self.dev)
                if is_boundary.sum() > 0 and self.eta_boundary > 0:
                    loss_bd = F.kl_div(logp[is_boundary], targets[is_boundary].detach(), reduction="batchmean")
                loss = loss_ce + self.eta_boundary * loss_bd
                
                # Use autograd.grad to bypass DeepSpeed reduction hooks in sub-loops
                params = [p for p in self.energy_scorer.parameters() if p.requires_grad]
                grads = torch.autograd.grad(loss, params, allow_unused=True)
                for p, g in zip(params, grads):
                    if g is not None:
                        p.grad = g
                
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()

                total_loss += float(loss.item())
                total_ce += float(loss_ce.item())
                total_bd += float(loss_bd.item())
                n_steps += 1

        return {
            "residual_loss": total_loss / max(n_steps, 1),
            "residual_ce": total_ce / max(n_steps, 1),
            "residual_boundary": total_bd / max(n_steps, 1),
            "residual_anchor": 0.0,
        }

    def _sample_old_signature_witnesses(
        self,
        current_task_idx: int,
        samples_per_task: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rows: list[np.ndarray] = []
        owners: list[int] = []
        for task_idx in range(current_task_idx):
            task_id = self._expert_ids[task_idx]
            components = self._stats[task_id].components
            if not components or samples_per_task <= 0:
                continue
            probabilities = np.asarray([comp.pi for comp in components], dtype=np.float64)
            probabilities /= probabilities.sum()
            chosen = self.rng.choice(
                len(components), size=samples_per_task, replace=True, p=probabilities
            )
            for component_idx in range(len(components)):
                count = int(np.sum(chosen == component_idx))
                if count <= 0:
                    continue
                sampled = components[component_idx].sample(
                    self.rng, count, score_dist=self.score_dist
                ).astype(np.float32)
                rows.extend(sampled)
                owners.extend([task_idx] * count)
        if not rows:
            return (
                np.empty((0, self.d), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        return np.stack(rows).astype(np.float32), np.asarray(owners, dtype=np.int64)

    @torch.no_grad()
    def _tilt_training_inputs(
        self,
        embeddings: np.ndarray,
        current_task_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute fixed logits and raw features for the only trainable head.

        Only reachable with router_mode='tilt' (optimize_tilt enforces it), where
        ``residual_scale`` is 0.0, so the rank-zero score returned first by
        ``_anchor_logits_with_base`` IS the pre-tilt routing base.
        """

        if self.router_mode != "tilt":
            raise RuntimeError("_tilt_training_inputs requires router_mode='tilt'")
        H = torch.from_numpy(np.asarray(embeddings, dtype=np.float32)).to(self.dev)
        base_logits, _, _, mahal = self._anchor_logits_with_base(H)
        features = self._tilt_features(base_logits, mahal)
        fixed_logits = base_logits.detach().clone()
        for task_idx, head in enumerate(self.tilt_heads):
            if task_idx == current_task_idx:
                continue
            fixed_logits[:, task_idx] += head(features[:, task_idx, :]).detach()
        return fixed_logits.detach(), features[:, current_task_idx, :].detach()

    def optimize_tilt(
        self,
        h_current: np.ndarray,
        loss_matrix: np.ndarray,
        current_task_id: Union[int, str],
        *,
        stability_samples_per_task: int = 50,
    ) -> Dict[str, object]:
        """Fit only the current task-local conditional-regret tilt head.

        ``loss_matrix[i,v]`` is a held-out dev loss of frozen expert ``v`` on
        current-task example ``i``.  Old task heads are bitwise frozen.  Graph
        values returned here are diagnostic signed/magnitude fluxes derived
        from the fitted objective; they are never model inputs.
        """

        if self.router_mode != "tilt":
            raise RuntimeError("optimize_tilt requires router_mode='tilt'")
        task_id = str(current_task_id)
        if task_id not in self._expert_ids:
            raise KeyError(f"unknown current task {task_id!r}")
        current_idx = self._expert_ids.index(task_id)
        if current_idx != len(self._expert_ids) - 1:
            raise ValueError("only the newly appended final task head may be fitted")
        if len(self.tilt_heads) != len(self._expert_ids):
            raise RuntimeError("tilt head/task count mismatch")

        current = np.asarray(h_current, dtype=np.float32)
        losses_np = np.asarray(loss_matrix, dtype=np.float32)
        expected = (len(current), len(self._expert_ids))
        if current.ndim != 2 or current.shape[1] != self.d:
            raise ValueError(f"current dev embeddings must be (n,{self.d}), got {current.shape}")
        if losses_np.shape != expected:
            raise ValueError(f"loss_matrix must have shape {expected}, got {losses_np.shape}")
        if not np.isfinite(current).all() or not np.isfinite(losses_np).all():
            raise ValueError("tilt inputs contain NaN/Inf")

        old_states = [
            {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            for head in self.tilt_heads[:-1]
        ]
        for head in self.tilt_heads:
            for parameter in head.parameters():
                parameter.requires_grad = False
        current_head = self.tilt_heads[current_idx]
        for parameter in current_head.parameters():
            parameter.requires_grad = True

        old_h, old_owner_np = self._sample_old_signature_witnesses(
            current_idx, int(stability_samples_per_task)
        )
        fixed_current, features_current = self._tilt_training_inputs(current, current_idx)
        if len(old_h):
            fixed_old, features_old = self._tilt_training_inputs(old_h, current_idx)
            normalizer_data = torch.cat([features_current, features_old], dim=0)
            old_owner = torch.from_numpy(old_owner_np).long().to(self.dev)
        else:
            fixed_old = torch.empty((0, len(self._expert_ids)), device=self.dev)
            features_old = torch.empty((0, TaskLocalTiltHead.feature_dim), device=self.dev)
            normalizer_data = features_current
            old_owner = torch.empty((0,), dtype=torch.long, device=self.dev)
        current_head.fit_normalizer(normalizer_data)

        losses = torch.from_numpy(losses_np).to(self.dev).to(fixed_current.dtype)
        delta = losses - losses[:, current_idx : current_idx + 1]
        target_current = torch.full(
            (len(current),), current_idx, dtype=torch.long, device=self.dev
        )
        reference_current = F.softmax(fixed_current, dim=-1).detach()
        reference_old = F.softmax(fixed_old, dim=-1).detach() if len(old_h) else None

        objective = self.tilt_objective
        use_risk = objective in {"observed_only", "no_trust_region", "full"}
        use_stability = objective in {"stability_only", "no_trust_region", "full"}
        use_trust = objective in {"observed_only", "stability_only", "full"}
        use_logistic = objective == "proper_logistic"

        optimizer = torch.optim.AdamW(
            current_head.parameters(),
            lr=self.tilt_lr,
            weight_decay=self.tilt_weight_decay,
        )
        final_terms: dict[str, float] = {}
        for _ in range(self.tilt_epochs):
            optimizer.zero_grad()
            current_tilt = current_head(features_current)
            logits_current = fixed_current.clone()
            logits_current[:, current_idx] += current_tilt
            post_current = F.softmax(logits_current, dim=-1)
            log_post_current = F.log_softmax(logits_current, dim=-1)

            risk = (post_current * delta).sum(dim=-1).mean()
            trust = (
                post_current
                * (log_post_current - torch.log(reference_current.clamp_min(1e-12)))
            ).sum(dim=-1).mean()
            current_ce = F.cross_entropy(logits_current, target_current)

            capture = torch.zeros((), device=self.dev, dtype=logits_current.dtype)
            old_ce = torch.zeros_like(capture)
            if len(old_h):
                old_tilt = current_head(features_old)
                logits_old = fixed_old.clone()
                logits_old[:, current_idx] += old_tilt
                post_new = F.softmax(logits_old, dim=-1)[:, current_idx]
                capture = -torch.log1p(-post_new.clamp(max=1.0 - 1e-7)).mean()
                old_ce = F.cross_entropy(logits_old, old_owner)

            total = torch.zeros_like(risk)
            if use_logistic:
                total = current_ce + (old_ce if len(old_h) else 0.0)
            else:
                if use_risk:
                    total = total + risk
                if use_trust and self.tilt_tau > 0:
                    total = total + self.tilt_tau * trust
                if use_stability and len(old_h) and self.tilt_lambda > 0:
                    total = total + self.tilt_lambda * capture
            total.backward()
            torch.nn.utils.clip_grad_norm_(current_head.parameters(), 5.0)
            optimizer.step()
            final_terms = {
                "total": float(total.detach()),
                "risk": float(risk.detach()),
                "trust_kl": float(trust.detach()),
                "capture": float(capture.detach()),
                "current_ce": float(current_ce.detach()),
                "old_ce": float(old_ce.detach()),
            }

        for parameter in current_head.parameters():
            parameter.requires_grad = False
        for idx, state in enumerate(old_states):
            actual = self.tilt_heads[idx].state_dict()
            for key, expected_tensor in state.items():
                if not torch.equal(actual[key].detach().cpu(), expected_tensor):
                    raise AssertionError(f"old tilt head {idx} changed at tensor {key}")

        with torch.no_grad():
            fitted_tilt = current_head(features_current)
            fitted_logits = fixed_current.clone()
            fitted_logits[:, current_idx] += fitted_tilt
            fitted_post = F.softmax(fitted_logits, dim=-1)
            base_expected = (reference_current * losses).sum(dim=-1).mean()
            fitted_expected = (fitted_post * losses).sum(dim=-1).mean()
            signed_flux: dict[str, float] = {}
            magnitude_flux: dict[str, float] = {}
            for old_idx in range(current_idx):
                signed = (
                    fitted_post[:, current_idx]
                    * fitted_post[:, old_idx]
                    * (losses[:, current_idx] - losses[:, old_idx])
                )
                signed_flux[self._expert_ids[old_idx]] = float(signed.mean())
                magnitude_flux[self._expert_ids[old_idx]] = float(signed.abs().mean())

            capture_before = capture_after = 0.0
            hard_capture_before = hard_capture_after = 0.0
            if len(old_h):
                old_tilt = current_head(features_old)
                fitted_old = fixed_old.clone()
                fitted_old[:, current_idx] += old_tilt
                before_post = reference_old[:, current_idx]
                after_post = F.softmax(fitted_old, dim=-1)[:, current_idx]
                capture_before = float(before_post.mean())
                capture_after = float(after_post.mean())
                hard_capture_before = float(
                    (reference_old.argmax(dim=-1) == current_idx).float().mean()
                )
                hard_capture_after = float(
                    (fitted_old.argmax(dim=-1) == current_idx).float().mean()
                )

        return {
            "tilt_objective": objective,
            "n_current_dev": int(len(current)),
            "n_old_signature_witnesses": int(len(old_h)),
            "tau": self.tilt_tau,
            "lambda_capture": self.tilt_lambda,
            "epochs": self.tilt_epochs,
            "lr": self.tilt_lr,
            "final_terms": final_terms,
            "expected_loss_before": float(base_expected),
            "expected_loss_after": float(fitted_expected),
            "expected_loss_delta": float(fitted_expected - base_expected),
            "mean_new_probability_on_old_before": capture_before,
            "mean_new_probability_on_old_after": capture_after,
            "hard_new_capture_on_old_before": hard_capture_before,
            "hard_new_capture_on_old_after": hard_capture_after,
            "head_parameter_norm": float(
                torch.sqrt(
                    sum((parameter.detach() ** 2).sum() for parameter in current_head.parameters())
                )
            ),
            "signed_regret_flux_to_old_tasks": signed_flux,
            "magnitude_regret_flux_to_old_tasks": magnitude_flux,
            "old_heads_bitwise_unchanged": True,
        }

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        stats_data = {eid: stats.to_dict() for eid, stats in self._stats.items()}
        # main.tex:890-892: the persistent artifact of the paper's method is the
        # per-task signature ONLY -- {mu, s^2, nu, n, pi} per component plus the
        # dependence factor {D, B} -- sized "225KB ... (41KB marginal, 184KB
        # dependence)" at K=5, r=8, d=1024, float32.  Nothing that belongs to an
        # abandoned variant (trained residual energy head, tilt heads, the
        # Bhattacharyya topology parameters that build the graph) may be written
        # on the copula path, or the artifact is not the one the paper costs.
        payload = dict(
            stats_data=stats_data,
            expert_ids=np.array(self._expert_ids),
            K=self.K,
            shrinkage=self.shrinkage,
            til_degradation=self.til_degradation,
            score_dist=self.score_dist,
            router_mode=self.router_mode,
            partition_mode=self.partition_mode,
            partition_seed=self.partition_seed,
            copula_rank=self.copula_rank,
            copula_pit_eps=self.copula_pit_eps,
        )
        if self.router_mode != "copula":
            # Ablation-only state: the graph/topology hyperparameters that drive
            # _rebuild_graph and the residual-boundary sampler, and the tilt
            # optimizer settings.  None of these appears in main.tex.
            payload.update(
                topology_k=self.topology_k,
                boundary_thresh=self.boundary_thresh,
                tilt_objective=self.tilt_objective,
                tilt_lr=self.tilt_lr,
                tilt_epochs=self.tilt_epochs,
                tilt_tau=self.tilt_tau,
                tilt_lambda=self.tilt_lambda,
                tilt_weight_decay=self.tilt_weight_decay,
            )
        np.savez_compressed(os.path.join(path, "tbdpen_stats.npz"), **payload)
        if self.router_mode == "copula":
            # main.tex:464 "No router-training step exists": there is no trained
            # router state to persist.  Writing the zero-initialized residual MLP
            # here would add ~0.8MB of non-paper state to a 225KB signature.
            pass
        elif self.router_mode == "tilt":
            energy_payload = {
                "format_version": 2,
                "legacy_energy_scorer": self.energy_scorer.state_dict(),
                "tilt_feature_version": 1,
                "tilt_heads": [head.state_dict() for head in self.tilt_heads],
            }
            torch.save(energy_payload, os.path.join(path, "tbdpen_energy.pt"))
        else:
            # Preserve the historical payload for every legacy router mode.
            torch.save(self.energy_scorer.state_dict(), os.path.join(path, "tbdpen_energy.pt"))
        with open(os.path.join(path, "router_type.txt"), "w") as f:
            f.write("tbdpen\n")

    def load(self, path: str) -> None:
        stats_path = os.path.join(path, "tbdpen_stats.npz")
        if not os.path.exists(stats_path):
            return
        data = np.load(stats_path, allow_pickle=True)
        self.K = int(data["K"].item() if hasattr(data["K"], "item") else data["K"])
        self.shrinkage = str(data["shrinkage"].item() if hasattr(data["shrinkage"], "item") else data["shrinkage"])
        self.til_degradation = bool(data["til_degradation"].item() if hasattr(data["til_degradation"], "item") else data["til_degradation"])
        # A copula checkpoint deliberately omits the graph/topology parameters
        # (see save(); main.tex:890-892 fixes the signature contents), so these
        # are optional and fall back to the constructor values, which are used
        # only by the ablation modes.
        if "topology_k" in data.files:
            self.topology_k = int(data["topology_k"].item() if hasattr(data["topology_k"], "item") else data["topology_k"])
        if "boundary_thresh" in data.files:
            self.boundary_thresh = float(data["boundary_thresh"].item() if hasattr(data["boundary_thresh"], "item") else data["boundary_thresh"])
        if "score_dist" in data.files:
            self.score_dist = _normalize_score_dist(str(data["score_dist"].item()))
        if "router_mode" in data.files:
            stored_mode = _normalize_router_mode(str(data["router_mode"].item()))
            # The checkpoint stays authoritative -- a frozen signature must score
            # the way it was fitted -- but the downgrade must not be SILENT. A
            # caller that asked for the paper's copula router and gets back a
            # 'full'/'score' checkpoint would otherwise route at rank 0 while
            # believing it ran at rank r, which is exactly the failure that
            # invalidates a table without leaving a trace.
            if stored_mode != self.router_mode:
                print(
                    f"[TBDPEN] WARNING: checkpoint router_mode={stored_mode!r} overrides "
                    f"the requested {self.router_mode!r} ({stats_path}). Scores below are "
                    f"{stored_mode!r}, not {self.router_mode!r}."
                )
            self.router_mode = stored_mode
            self.residual_scale = 1.0 if self.router_mode in {"residual", "full"} else 0.0
        # r and eps_u are part of the frozen signature (supplementary App B.2), so
        # they must come back with it. They were written by save() and previously
        # dropped here, leaving the constructor default in force: a reloaded
        # signature then scored under an epsilon that never fitted it.
        if "copula_rank" in data.files:
            self.copula_rank = int(data["copula_rank"].item())
        if "copula_pit_eps" in data.files:
            self.copula_pit_eps = float(data["copula_pit_eps"].item())
        self.tilt_objective = _normalize_tilt_objective(
            str(data["tilt_objective"].item()) if "tilt_objective" in data.files else "none"
        )
        for key, default in (
            ("tilt_lr", self.tilt_lr),
            ("tilt_epochs", self.tilt_epochs),
            ("tilt_tau", self.tilt_tau),
            ("tilt_lambda", self.tilt_lambda),
            ("tilt_weight_decay", self.tilt_weight_decay),
        ):
            if key in data.files:
                value = data[key].item()
                setattr(self, key, int(value) if key == "tilt_epochs" else float(value))
        self.partition_mode = _normalize_partition_mode(
            str(data["partition_mode"].item())
            if "partition_mode" in data.files else "kmeans"
        )
        self.partition_seed = (
            int(data["partition_seed"].item())
            if "partition_seed" in data.files else 42
        )
        self._expert_ids = [str(x) for x in list(data["expert_ids"])]
        stats_dict = data["stats_data"].item()
        self._stats = {
            str(eid): BayesianPrototypeStatistics.from_dict(sdata)
            for eid, sdata in stats_dict.items()
        }
        self._rebuild_graph()
        energy_path = os.path.join(path, "tbdpen_energy.pt")
        if os.path.exists(energy_path):
            try:
                state = torch.load(energy_path, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(energy_path, map_location="cpu")
            if isinstance(state, dict) and int(state.get("format_version", 0)) >= 2:
                self.energy_scorer.load_state_dict(state["legacy_energy_scorer"])
                head_states = list(state.get("tilt_heads", []))
                self.tilt_heads = nn.ModuleList(
                    [TaskLocalTiltHead() for _ in range(len(head_states))]
                ).to(self.dev)
                for head, head_state in zip(self.tilt_heads, head_states):
                    head.load_state_dict(head_state)
                    for parameter in head.parameters():
                        parameter.requires_grad = False
                if self.router_mode == "tilt" and len(self.tilt_heads) != len(self._expert_ids):
                    raise ValueError(
                        f"tilt checkpoint has {len(self.tilt_heads)} heads for "
                        f"{len(self._expert_ids)} tasks"
                    )
            else:
                self.energy_scorer.load_state_dict(state)
                if self.router_mode == "tilt":
                    raise ValueError("tilt router checkpoint is missing versioned tilt heads")

    def summary(self) -> dict:
        component_counts = {
            eid: len(stats.components)
            for eid, stats in self._stats.items()
        }
        return {
            "router": "T-BDPEN",
            "n_tasks": len(self._expert_ids),
            "task_ids": self._expert_ids,
            "K": self.K,
            "component_counts": component_counts,
            "n_components": sum(component_counts.values()),
            "til_degradation": self.til_degradation,
            "shrinkage": self.shrinkage,
            "score_dist": self.score_dist,
            "router_mode": self.router_mode,
            "tilt_objective": self.tilt_objective,
            "n_tilt_heads": len(self.tilt_heads),
            "deterministic_inference": self.deterministic_inference,
            "partition_mode": self.partition_mode,
            "partition_seed": self.partition_seed,
            "graph_edges": sum(len(v) for v in self._graph.values()) // 2,
        }
