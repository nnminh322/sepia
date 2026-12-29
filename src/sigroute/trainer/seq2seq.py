"""
SigRoute seq2seq trainer for the T5 backbone — clean, self-contained.

A plain ``transformers.Seq2SeqTrainer`` subclass (no copied GainLoRA base). It adds
the two SigRoute method contributions on top of the stock seq2seq training loop:

  * **Distributional task signatures + dependence-corrected routing**
    (main.tex "Distributional Task Signatures" / "Low-Rank Dependence-Corrected
    Routing").  A :class:`TBDPENRouter` (defined in
    ``src/sigroute/router/router.py``) holds one Student-t mixture signature per
    task plus the component overlap graph.  The current signature is fitted once
    before expert training; ``on_task_end`` keeps it fixed and then calls
    ``optimize_residual``.  Signature embeddings come from the model's **frozen T5
    encoder** mean-pool (``frozen_embed``) — the same space the router scores in at
    inference.

    NOTE: the learned residual energy head that ``optimize_residual`` trains is
    the abandoned ``router_mode='full'`` path and is NOT part of the paper's
    method, which is training-free at the router.  It is kept for the ablation.

  * **Competition-aware training of the new expert** (main.tex
    "Competition-Aware Training of the New Expert", Eq. 9).  ``compute_loss``
    re-weights the per-sample seq2seq cross-entropy by
    ``w = clip(rarity·(1+λ_b·boundary))`` — the geometry-aware base loss — and
    applies the batch-mean adaptive label smoothing derived from the same
    ambiguity summary.  ``create_optimizer`` gives LoRA-B an 8× learning rate
    (LoRA+).

During training the routing is the current expert only (``routing_state.weights=None``);
at inference the orchestration sets per-sample one-hot weights from :meth:`route`.

Signature/expert config is read from ``TBDPEN_T5_*`` env vars (set by the shell; the
env-var names are frozen); the router is built here so the orchestration stays thin.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Seq2SeqTrainer, TrainerCallback

from src.sigroute.router.router import TBDPENRouter
import src.sigroute.backbone.t5 as backbone
import src.sigroute.expert.bank as expert_bank


class _BestExpertCallback(TrainerCallback):
    """On each dev evaluation, snapshot the current expert if dev metric improved.

    Lightweight alternative to ``load_best_model_at_end`` (which would checkpoint the
    whole ~3GB T5 every epoch): we keep only the current LoRA expert's A/B (~5MB) in
    RAM and restore the best one after training. Same effect, no heavy disk I/O.
    """

    def __init__(self, trainer):
        self.trainer = trainer

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        self.trainer._maybe_update_best(metrics)


class _EvalEveryCallback(TrainerCallback):
    """Throttle per-epoch dev eval to once every ``n`` epochs (last epoch always evals).

    ``n=1`` → every epoch (default); ``n=3/5`` → fewer evals = faster; ``n<=0`` → never
    eval (use the final-epoch model). Runs after the default flow callback so it can veto
    the eval it scheduled.
    """

    def __init__(self, n: int):
        self.n = int(n)

    def on_epoch_end(self, args, state, control, **kwargs):
        ep = round(state.epoch or 0)
        is_last = ep >= round(args.num_train_epochs)
        if self.n <= 0:
            control.should_evaluate = False
        elif not is_last and (ep % self.n != 0):
            control.should_evaluate = False
        return control


def _ef(name, default):
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default


def _ei(name, default):
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else default


def _eb(name, default):
    v = os.environ.get(name)
    return (v == "1" or str(v).lower() == "true") if v not in (None, "") else default


class T5SepiaTrainer(Seq2SeqTrainer):
    """Seq2SeqTrainer + SigRoute router + geometry-aware base loss + LoRA+."""

    def __init__(
        self,
        *args,
        task_order: List[str],
        cur_task_id: int,
        srt_load_path: Optional[str] = None,
        srt_max_emb_samples: int = 500,
        strict_router_load: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.task_order = list(task_order)
        self.cur_task_id = int(cur_task_id)
        self.srt_load_path = srt_load_path
        self.srt_max_emb_samples = int(srt_max_emb_samples)
        self.strict_router_load = bool(strict_router_load)

        # ── router (Contribution 1) ────────────────────────────────────────
        d = int(getattr(self.model.config, "d_model", 1024))
        self.router = TBDPENRouter(
            d=d,
            K=_ei("TBDPEN_T5_K", 5),
            shrinkage=os.environ.get("TBDPEN_T5_SHRINKAGE", "ss_diag"),
            til_degradation=_eb("TBDPEN_T5_TIL_DEGRADATION", False),
            topology_k=_ei("TBDPEN_T5_TOPOLOGY_K", 8),
            residual_hidden=_ei("TBDPEN_T5_ENERGY_HIDDEN", 128),
            residual_lr=_ef("TBDPEN_T5_RESIDUAL_LR", 1e-3),
            residual_epochs=_ei("TBDPEN_T5_RESIDUAL_EPOCHS", 5),
            eta_boundary=_ef("TBDPEN_T5_ETA_BOUNDARY", 0.5),
            n_confident=_ei("TBDPEN_T5_N_CONFIDENT", 50),
            n_boundary=_ei("TBDPEN_T5_N_BOUNDARY", 100),
            score_dist=os.environ.get("TBDPEN_T5_SCORE", "student_t"),   # E3a ablation
            # SigRoute default router: closed-form Student-t + low-rank copula
            # correction (training-free). 'full'/'residual'/'score'/'tilt' remain
            # available for ablation reproduction of the learned alternative.
            router_mode=os.environ.get("TBDPEN_T5_ROUTER_MODE", "copula"),
            copula_rank=_ei("TBDPEN_T5_COPULA_RANK", 8),
            deterministic_inference=_eb("TBDPEN_T5_DETERMINISTIC_ROUTE", False),
            # The main launcher couples this to the requested run seed.  With
            # no override, 42 preserves the historical behavior exactly.
            partition_seed=_ei("TBDPEN_T5_ROUTER_SEED", 42),
            device="cpu",
        )
        if self.srt_load_path:
            try:
                if self.strict_router_load:
                    missing = [
                        name for name in ("tbdpen_stats.npz", "tbdpen_energy.pt")
                        if not os.path.isfile(os.path.join(self.srt_load_path, name))
                    ]
                    if missing:
                        raise FileNotFoundError(
                            f"incomplete router checkpoint {self.srt_load_path}: missing {missing}"
                        )
                self.router.load(self.srt_load_path)
                print(f"[T5-SIGROUTE] router signatures loaded from {self.srt_load_path}: "
                      f"{list(self.router.signatures.keys())}")
            except Exception as exc:
                if self.strict_router_load:
                    raise RuntimeError(
                        f"[T5-SIGROUTE] strict router load failed from {self.srt_load_path}: {exc}"
                    ) from exc
                print(f"[T5-SIGROUTE] WARNING: router load failed ({exc})")

        # ── geometry-guided loss config (Contribution 2) ───────────────────
        self.geometry_embedding_dir = os.environ.get("TBDPEN_T5_EMBEDDING_DIR") or None
        geo_tasks_env = os.environ.get("TBDPEN_T5_GEOMETRY_TASKS", "")
        self.geometry_tasks = [t.strip() for t in geo_tasks_env.split(",") if t.strip()] or None
        # main.tex:458-463 / :357: the signature is fitted first and "the raw
        # embeddings are then discarded". Nothing but this flag survives the fit;
        # the embedding matrix is never held on the instance during training.
        self._signature_fitted = False
        self.geo_loss_enabled = _eb("TBDPEN_T5_GEO_LOSS", True)
        self.rarity_gamma = _ef("TBDPEN_T5_RARITY_GAMMA", 0.6)
        self.rarity_min = _ef("TBDPEN_T5_RARITY_MIN", 0.5)
        self.rarity_max = _ef("TBDPEN_T5_RARITY_MAX", 3.0)
        self.boundary_lambda = _ef("TBDPEN_T5_BOUNDARY_LAMBDA", 1.0)
        self.weight_min = _ef("TBDPEN_T5_WEIGHT_MIN", 0.5)
        self.weight_max = _ef("TBDPEN_T5_WEIGHT_MAX", 3.0)
        self.weight_strength = _ef("TBDPEN_T5_WEIGHT_STRENGTH", 0.5)
        self.normalize_weights = _eb("TBDPEN_T5_NORMALIZE_WEIGHTS", True)
        self.geo_label_smoothing = _ef("TBDPEN_T5_LABEL_SMOOTHING", 0.05)
        self.include_component_entropy = _eb("TBDPEN_T5_COMPONENT_ENTROPY", True)
        self.use_lora_plus = _eb("TBDPEN_T5_LORA_PLUS", True)
        self.lora_plus_lr_b_ratio = _ef("TBDPEN_T5_LORA_PLUS_RATIO", 8.0)
        self._geo_log_count = 0

        # ── Directed Reclaimability (DR) — the second term of Eq. (13) ────────
        # main.tex:427-447 defines the complete stage-t objective as
        # L_t = L_base + eta_DR * E-hat_B[c * kappa * KL], so the DR term is part
        # of the method, not an add-on: it is ON by default and only t=1
        # (main.tex:425-426) or an explicit TBDPEN_T5_DIRECTED_RECLAIM=0 ablation
        # turns it off.
        self.dr_enabled = _eb("TBDPEN_T5_DIRECTED_RECLAIM", True)
        self._dr_controller = None
        self._dr_cfg = None
        self._dr_log_count = 0
        if self.dr_enabled:
            from src.sigroute.expert.directed_teacher import DRConfig
            self._dr_cfg = DRConfig(
                enabled=True,
                eta=_ef("TBDPEN_T5_DR_ETA", 0.5),
                # Teacher-admissibility threshold. 0.8 is the reported method;
                # 0.0 admits every u < t and recovers the unrestricted
                # Eq. (10)-(11).
                tau_g=_ef("TBDPEN_T5_DR_TAU_G", 0.8),
                kappa_floor=_ef("TBDPEN_T5_DR_KAPPA_FLOOR", 0.0),
                mode=os.environ.get("TBDPEN_T5_DR_MODE", "full").strip().lower(),
                control=os.environ.get("TBDPEN_T5_DR_CONTROL", "gated").strip().lower(),
                temp=_ef("TBDPEN_T5_DR_TEMP", 1.0),
                kl_direction=os.environ.get(
                    "TBDPEN_T5_DR_KL_DIRECTION", "teacher_student"
                ).strip().lower(),
                # "gated" = the self-normalized E-hat_B of the appendix, to which
                # eta_DR=0.5 is calibrated. "batch" divides by B instead; see the
                # DRConfig field comment.
                kl_norm=os.environ.get(
                    "TBDPEN_T5_DR_NORM", "gated"
                ).strip().lower(),
            )
            if self._dr_cfg.kl_norm not in {"batch", "gated"}:
                raise ValueError(
                    "TBDPEN_T5_DR_NORM must be one of 'batch', 'gated', got "
                    f"{self._dr_cfg.kl_norm!r}"
                )
            if self._dr_cfg.kl_direction not in {"teacher_student", "student_teacher"}:
                raise ValueError(
                    "TBDPEN_T5_DR_KL_DIRECTION must be one of 'teacher_student', "
                    f"'student_teacher', got {self._dr_cfg.kl_direction!r}"
                )
            if self._dr_cfg.control not in {
                "gated", "ungated_kd", "ungated_kd_fixed_eta",
                "c_only", "kappa_only", "random_teacher",
            }:
                raise ValueError(
                    "TBDPEN_T5_DR_CONTROL must be one of 'gated', 'ungated_kd', "
                    "'ungated_kd_fixed_eta', 'c_only', 'kappa_only', 'random_teacher', got "
                    f"{self._dr_cfg.control!r}"
                )
            if self._dr_cfg.control == "ungated_kd" and self._dr_cfg.mode != "full":
                raise ValueError(
                    "TBDPEN_T5_DR_CONTROL=ungated_kd requires TBDPEN_T5_DR_MODE=full"
                )
            # The direction switch only exists inside the FULL-vocab KL. DR-v2
            # ("restricted") distils a renormalized option set and calls
            # directed_reclaim_term_restricted, which by design never reads
            # cfg.kl_direction -- see the comment above that function. Accepting
            # the pair silently would hand back a "reverse KL" row that is a byte
            # copy of the published row, which is precisely the silent fallback
            # this repo's README names as its top hazard. Refuse instead; the
            # default direction with any mode is unaffected.
            if (self._dr_cfg.kl_direction != "teacher_student"
                    and self._dr_cfg.mode != "full"):
                raise ValueError(
                    "TBDPEN_T5_DR_KL_DIRECTION="
                    f"{self._dr_cfg.kl_direction!r} requires TBDPEN_T5_DR_MODE=full; "
                    f"mode={self._dr_cfg.mode!r} uses the restricted DR-v2 term, which "
                    "has no direction switch and would ignore the request"
                )
            # Seed priority: explicit override > the exported router seed >
            # the parsed training seed. The raw SEED env var is deliberately NOT
            # used as the base: run_t5_sepia_cl.sh keeps SEED as an unexported
            # shell variable, so a direct `--seed 43` invocation would leave it
            # absent from the child environment and silently fall back to 42.
            _dr_seed_default = int(
                os.environ.get("TBDPEN_T5_ROUTER_SEED", getattr(self.args, "seed", 42))
            )
            self._dr_rng = np.random.default_rng(
                int(os.environ.get(
                    "TBDPEN_T5_DR_RANDOM_TEACHER_SEED",
                    _dr_seed_default,
                ))
            )
            self._dr_schema_ids = {}
            print(f"[DR] enabled (T5): {self._dr_cfg}")

        # best-dev expert selection (lightweight; see _BestExpertCallback)
        self._best_dev_metric = None
        self._best_expert_state = None
        self.add_callback(_BestExpertCallback(self))
        self.add_callback(_EvalEveryCallback(_ei("TBDPEN_T5_EVAL_EVERY", 1)))

        # Training DR reads the same causal current-task signature/graph even
        # when geometry-weighted CE is disabled.  Eval already loads router_i,
        # including the current task, so it must never append/refit that task.
        from src.sigroute.expert._admissibility import should_initialize_training_topology
        if should_initialize_training_topology(
            self.args.do_train,
            self.geo_loss_enabled,
            self.dr_enabled,
        ):
            self._init_geometry_topology()

    # ── best-dev expert snapshot / restore + routing for dev eval ───────────
    def _maybe_update_best(self, metrics) -> None:
        if not metrics:
            return
        m = metrics.get("eval_rougeL", metrics.get("eval_exact_match"))
        if m is None:
            return
        if self._best_dev_metric is None or m > self._best_dev_metric:
            self._best_dev_metric = m
            self._best_expert_state = expert_bank.save_current_expert(self.model)  # (A,B) CPU dicts
            print(f"[T5-SIGROUTE] best dev metric={m:.3f} → snapshot current expert")

    def restore_best_expert(self) -> None:
        if self._best_expert_state is None:
            return
        a_dict, b_dict = self._best_expert_state
        for name, layer in expert_bank.iter_lora_layers(self.model):
            idx = layer.n_experts - 1
            with torch.no_grad():
                layer.lora_A[idx].copy_(a_dict[name].to(layer.lora_A[idx].device))
                layer.lora_B[idx].copy_(b_dict[name].to(layer.lora_B[idx].device))
        print(f"[T5-SIGROUTE] restored best-dev expert (metric={self._best_dev_metric:.3f})")

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **kwargs):
        # In-training dev eval is the CURRENT task → route to the current expert.
        expert_bank.set_routing_weights(model, None)
        return super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys=ignore_keys, **kwargs
        )

    # ── signature-only geometry topology for the causal task prefix ─────────
    def _geometry_emb_path(self, task_name: str) -> Optional[str]:
        if not self.geometry_embedding_dir:
            return None
        benchmark = "SuperNI" if str(task_name).startswith("task") else "Long_Sequence"
        cand = os.path.join(self.geometry_embedding_dir, benchmark, task_name, "train.npz")
        if os.path.exists(cand):
            return cand
        cand2 = os.path.join(self.geometry_embedding_dir, task_name, "train.npz")
        return cand2 if os.path.exists(cand2) else None

    def _init_geometry_topology(self) -> None:
        expected_prefix = [str(task) for task in self.task_order[: self.cur_task_id + 1]]
        requested = [str(task) for task in (self.geometry_tasks or expected_prefix)]
        cur_task = expected_prefix[-1]
        if requested != expected_prefix:
            raise ValueError(
                "[T5-SIGROUTE] non-causal geometry list rejected. Expected prefix "
                f"{expected_prefix}, got {requested}."
            )

        expected_old = expected_prefix[:-1]
        loaded_ids = [str(task) for task in self.router.signatures.keys()]
        if loaded_ids != expected_old:
            raise ValueError(
                "[T5-SIGROUTE] causal router state mismatch. Expected prior signatures "
                f"{expected_old}, found {loaded_ids}. Load task t-1's router checkpoint first."
            )

        p = self._geometry_emb_path(cur_task)
        if p is None:
            raise FileNotFoundError(
                f"[T5-SIGROUTE] geometry embeddings missing for current task '{cur_task}'. "
                "Extract the current task before training it."
            )
        emb = np.load(p, allow_pickle=True)["embeddings"].astype(np.float32)
        self.router.add_task(task_id=cur_task, h_train=emb)
        # main.tex:458-461: "The raw embeddings are then discarded. Next, it
        # trains the new expert." The fitted signature is frozen from here on, so
        # drop the fitting corpus before a single training step runs. The
        # per-batch geometry of Eq. (12) is re-encoded from the frozen backbone
        # in compute_loss (_batch_frozen_embedding); nothing is retained.
        del emb
        self._signature_fitted = True
        actual_ids = [str(task) for task in self.router.signatures.keys()]
        if actual_ids != expected_prefix:
            raise RuntimeError(
                "[T5-SIGROUTE] adding the current signature produced a non-causal state: "
                f"expected {expected_prefix}, found {actual_ids}."
            )
        print(
            f"[T5-SIGROUTE] causal geometry: cur={cur_task}, "
            f"signatures={actual_ids}, old_embedding_reads=0"
        )

    # ── frozen-encoder embeddings ──────────────────────────────────────────
    def _batch_frozen_embedding(self, inputs: Dict) -> np.ndarray:
        h = backbone.frozen_embed(self.model, inputs["input_ids"], inputs["attention_mask"])
        return h.detach().float().cpu().numpy()

    @torch.no_grad()
    def _extract_task_embeddings(self, max_samples: int) -> np.ndarray:
        """Frozen-encoder embeddings over the current task's training set."""
        loader = self.get_train_dataloader()
        embs = []
        seen = 0
        for batch in loader:
            embs.append(self._batch_frozen_embedding(batch))
            seen += batch["input_ids"].shape[0]
            if max_samples and seen >= max_samples:
                break
        return np.concatenate(embs, axis=0) if embs else np.zeros((0, self.model.config.d_model), np.float32)

    # ── on task end: signature + energy residual (Contribution 1) ──────────
    def on_task_end(self) -> None:
        cur_task = self.task_order[self.cur_task_id]
        # The current signature was fitted once, before expert training, from
        # the causal current-task cache, and the raw embeddings were discarded
        # there (main.tex:458-461). Keep that exact state for routing; refitting
        # from a newly shuffled subset would make expert geometry and the saved
        # router disagree.
        h_np = None
        if not self._signature_fitted:
            # Geometry weighting and DR were both off, so nothing has fitted the
            # signature yet: fit it now from the CURRENT task only, then drop the
            # embeddings again.
            h_fit = self._extract_task_embeddings(self.srt_max_emb_samples)
            if h_fit.shape[0] == 0:
                print(f"[T5-SIGROUTE] WARNING: no embeddings for task '{cur_task}'")
                return
            self.router.add_task(task_id=str(cur_task), h_train=h_fit)
            self._signature_fitted = True
            h_np = h_fit[: self.srt_max_emb_samples]
        elif getattr(self.router, "router_mode", "copula") not in ("copula", "score"):
            # Only the abandoned learned-residual router ('full'/'residual',
            # ablation only — see the module docstring) consumes raw embeddings
            # after the fit. optimize_residual is a no-op for the paper's
            # closed-form router, so the default path re-encodes nothing.
            h_np = self._extract_task_embeddings(self.srt_max_emb_samples)[
                : self.srt_max_emb_samples
            ]
        try:
            router_seed_raw = os.environ.get("TBDPEN_T5_ROUTER_SEED")
            if router_seed_raw not in (None, ""):
                router_seed = int(router_seed_raw) + self.cur_task_id
                # A dedicated router RNG makes Full and router-only branches
                # start from the same stochastic trajectory, independently of
                # how much RNG the T5 training loop consumed beforehand.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(router_seed)
                    self.router.rng = np.random.default_rng(router_seed)
                    metrics = self.router.optimize_residual(
                        h_current=h_np,
                        current_task_id=str(cur_task),
                    )
            else:
                metrics = self.router.optimize_residual(h_current=h_np, current_task_id=str(cur_task))
            if metrics:
                print(f"[T5-SIGROUTE] energy: loss={metrics.get('residual_loss', 0):.4f} "
                      f"ce={metrics.get('residual_ce', 0):.4f} "
                      f"boundary={metrics.get('residual_boundary', 0):.4f}")
        except Exception as exc:
            if self.strict_router_load:
                raise
            print(f"[T5-SIGROUTE] WARNING: energy residual training skipped ({exc})")
        finally:
            # main.tex:357: only the frozen signature is retained.
            h_np = None
        s = self.router.summary()
        print(f"[T5-SIGROUTE] router: {s['n_tasks']} tasks, K={s['K']}, "
              f"components={s.get('n_components', '?')}, edges={s.get('graph_edges', '?')}")

    def save_router(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.router.save(path)

    # ── geometry-guided seq2seq loss (Contribution 2) ──────────────────────
    def _geometry_weights(self, h_np: np.ndarray, device) -> Dict[str, torch.Tensor]:
        cur_task = self.task_order[self.cur_task_id]
        # main.tex:369-371: "All geometric signals use the fixed rank-zero scores
        # S_u". training_geometry builds bprox = c_i = sigm(max_{u<t} S_u - S_t)
        # from the Eq. (4) task scores; the rank-r corrected score S^(r)
        # (route_debug's "final_logits") is never read for a training signal.
        geom = self.router.training_geometry(h_np, task_id=str(cur_task))
        pi = torch.as_tensor(geom["component_pi"], device=device, dtype=torch.float32)
        bprox = torch.as_tensor(geom["bprox"], device=device, dtype=torch.float32)
        cent = torch.as_tensor(geom["component_entropy"], device=device, dtype=torch.float32)

        rarity = torch.clamp((pi + 1e-8).pow(-self.rarity_gamma), self.rarity_min, self.rarity_max)
        # b_i = max(c_i, H_i^comp); see the note in trainer/causal.py on why the
        # per-component geom["cross_overlap"] constant stays out of this max.
        boundary = bprox
        if self.include_component_entropy:
            boundary = torch.maximum(boundary, cent)

        raw = rarity * (1.0 + self.boundary_lambda * boundary)
        if self.normalize_weights:
            raw = raw / raw.mean().clamp_min(1e-6)
        raw = 1.0 + self.weight_strength * (raw - 1.0)
        weights = torch.clamp(raw, self.weight_min, self.weight_max)

        ls = (
            (self.geo_label_smoothing * boundary).clamp(0.0, self.geo_label_smoothing)
            if self.geo_label_smoothing > 0
            else torch.zeros_like(rarity)
        )
        if self._geo_log_count < 3:
            def _r(x):
                xf = x.detach().float()
                return f"{xf.min():.3g}/{xf.mean():.3g}/{xf.max():.3g}"
            print(f"[T5-SIGROUTE] weights {_r(weights)} boundary {_r(boundary)}")
            self._geo_log_count += 1
        return {"weights": weights.detach(), "label_smoothing": ls.detach()}

    @staticmethod
    def _per_sample_seq2seq_ce(logits, labels, label_smoothing=None):
        """Per-sample CE for T5 (labels already aligned with logits; no causal shift)."""
        B, T, V = logits.shape
        eps = 0.0
        if label_smoothing is not None and label_smoothing.numel() > 0:
            eps = float(label_smoothing.detach().float().mean().clamp(0.0, 0.5).item())
        flat = F.cross_entropy(
            logits.reshape(-1, V).float(), labels.reshape(-1),
            ignore_index=-100, reduction="none", label_smoothing=eps,
        )
        token_loss = flat.view(B, T)
        mask = labels.ne(-100)
        denom = mask.sum(dim=1).clamp_min(1).to(token_loss.dtype)
        return (token_loss * mask.to(token_loss.dtype)).sum(dim=1) / denom

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Training routes to the current expert only.
        expert_bank.set_routing_weights(model, None)
        labels = inputs.get("labels")
        if not model.training or labels is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        # DR is an independent, opt-in contribution.  Keep the historical plain
        # CE fast path exactly as-is unless DR was explicitly enabled; when it is,
        # GEO_LOSS=0 must not silently disable the requested DR/KD experiment.
        if not self.geo_loss_enabled:
            if not (self.dr_enabled and self.cur_task_id > 0):
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, **kwargs,
            )
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[1]
            try:
                h_np = self._batch_frozen_embedding(inputs)
                dr = self._directed_reclaim_loss(model, inputs, logits, labels, h_np)
                if dr is not None:
                    loss = loss + dr
                    if self._dr_log_count < 3:
                        print(f"[DR] task={self.cur_task_id} dr_term={float(dr.detach()):.4g}")
                        self._dr_log_count += 1
            except Exception as exc:
                raise RuntimeError(
                    "[DR] explicitly enabled with GEO_LOSS=0, but its loss could not be computed"
                ) from exc
            finally:
                expert_bank.set_routing_weights(model, None)
            return (loss, outputs) if return_outputs else loss

        device = labels.device
        h_np = None
        try:
            h_np = self._batch_frozen_embedding(inputs)
            ctrl = self._geometry_weights(h_np, device)
            weights = ctrl["weights"]
            ls = ctrl["label_smoothing"] if self.geo_label_smoothing > 0 else None
        except Exception as exc:
            # Fail closed. Eq. (12) (main.tex:376-387) IS the base objective, so a
            # silent fall-through to unweighted CE would train and report a
            # different loss under the SigRoute name. _init_geometry_topology has
            # already asserted the signature exists, so this path is unreachable
            # in a healthy run.
            raise RuntimeError(
                "[T5-SIGROUTE] geometry weighting failed; refusing to train the "
                "unweighted objective in place of Eq. (12). Set TBDPEN_T5_GEO_LOSS=0 "
                "to request plain CE explicitly."
            ) from exc

        outputs = model(**inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[1]
        per_sample = self._per_sample_seq2seq_ce(logits, labels, label_smoothing=ls)
        if weights.numel() != per_sample.numel():
            weights = torch.ones_like(per_sample)
        loss = (weights * per_sample).sum() / weights.sum().clamp_min(1e-6)

        # Directed Reclaimability: add the teacher-imitation term where gates open.
        if self.dr_enabled and self.cur_task_id > 0 and h_np is not None:
            try:
                dr = self._directed_reclaim_loss(model, inputs, logits, labels, h_np)
                if dr is not None:
                    loss = loss + dr
                    if self._dr_log_count < 3:
                        print(f"[DR] task={self.cur_task_id} dr_term={float(dr.detach()):.4g}")
                        self._dr_log_count += 1
            finally:
                expert_bank.set_routing_weights(model, None)  # restore training default
        return (loss, outputs) if return_outputs else loss

    # ── Directed Reclaimability helpers (§3.4.2) ───────────────────────────
    def _ensure_dr_controller(self):
        if not self.dr_enabled or self.cur_task_id == 0:
            return None
        if self._dr_controller is not None:
            return self._dr_controller
        from src.sigroute.expert.directed_teacher import DirectedReclaimController
        self._dr_controller = DirectedReclaimController(
            self.router,
            self.task_order,
            self.cur_task_id,
            self._dr_cfg,
        )
        return self._dr_controller

    def _directed_reclaim_loss(self, model, inputs, student_logits, labels, h_np):
        ctrl = self._ensure_dr_controller()
        control = getattr(self._dr_cfg, "control", "gated")
        if control in ("ungated_kd", "ungated_kd_fixed_eta"):
            return self._ungated_kd_control_loss(
                ctrl, model, inputs, student_logits, labels, h_np,
            )
        if ctrl is None or not ctrl.any_active:
            return None
        from src.sigroute.expert.directed_teacher import directed_reclaim_term
        # main.tex:407-426: u*(x) = argmax_{u<t} S_u(z) and c_tu* = sigm(S_u* - S_t)
        # are rank-zero quantities. assign_teacher reads route_debug()["anchor_logits"],
        # which in the default copula router is exactly the rank-0 score S_u
        # (router.py:814-816); the corrected S^(r) is used only at inference.
        if control == "random_teacher":
            teacher_slot, b_prox = ctrl.assign_teacher_random(h_np, self._dr_rng)
        else:
            teacher_slot, b_prox = ctrl.assign_teacher(h_np)
        valid = teacher_slot >= 0
        if not valid.any():
            return None
        device = labels.device
        n_experts = self.cur_task_id + 1
        B = teacher_slot.shape[0]
        onehot = torch.zeros(B, n_experts, dtype=torch.float32)
        rows = np.nonzero(valid)[0]
        onehot[torch.from_numpy(rows), torch.from_numpy(teacher_slot[valid])] = 1.0
        expert_bank.set_routing_weights(model, onehot.to(device))
        with torch.no_grad():
            t_out = model(**inputs)
            teacher_logits = t_out.logits if hasattr(t_out, "logits") else t_out[1]
        expert_bank.set_routing_weights(model, None)
        # T5: labels are aligned with logits (no causal shift).
        mask = labels.ne(-100)
        safe = labels.clamp_min(0)
        gate = torch.from_numpy(valid.astype(np.float32)).to(device)
        b_prox_t = torch.from_numpy(b_prox).to(device)
        if getattr(self._dr_cfg, "mode", "full") == "restricted":
            # DR-v2: renormalized ranking distillation over the teacher task's
            # answer first-tokens — no kappa veto needed (zero mass conflict).
            from src.sigroute.expert.directed_teacher import directed_reclaim_term_restricted
            opt_ids = [self._dr_first_token_ids(int(s)) if s >= 0 else None for s in teacher_slot]
            return directed_reclaim_term_restricted(
                student_logits, teacher_logits, opt_ids, gate, b_prox_t, self._dr_cfg,
            )
        teacher_logp = F.log_softmax(teacher_logits.float(), dim=-1)
        gold_logp = teacher_logp.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
        return directed_reclaim_term(
            student_logits, teacher_logits, gold_logp, mask, gate, b_prox_t, self._dr_cfg,
            use_c=(control != "kappa_only"), use_kappa=(control != "c_only"),
        )

    def _dr_teacher_logits_for_slots(self, model, inputs, teacher_slot, device):
        """No-grad T5 teacher forward for an explicit per-sample expert slot."""
        B = int(teacher_slot.shape[0])
        n_experts = self.cur_task_id + 1
        onehot = torch.zeros(B, n_experts, dtype=torch.float32)
        rows = np.nonzero(teacher_slot >= 0)[0]
        if rows.size:
            onehot[torch.from_numpy(rows), torch.from_numpy(teacher_slot[rows])] = 1.0
        expert_bank.set_routing_weights(model, onehot.to(device))
        try:
            with torch.no_grad():
                t_out = model(**inputs)
            return t_out.logits if hasattr(t_out, "logits") else t_out[1]
        finally:
            expert_bank.set_routing_weights(model, None)

    def _ungated_kd_control_loss(self, ctrl, model, inputs, student_logits, labels, h_np):
        """Uniform top-old-expert KD, scalar-matched to the gated DR batch.

        Calibration uses the original DR controller and its actual frozen-teacher
        confidence, then detaches one scalar.  The control itself selects the
        highest-scoring expert from *all* old tasks and applies that scalar
        uniformly, removing both task-pair and per-example placement gates while
        preserving average auxiliary-loss strength.
        """
        if ctrl is None or not ctrl.any_active:
            return None
        if not bool(getattr(ctrl.router, "deterministic_inference", False)):
            raise RuntimeError(
                "ungated-KD requires TBDPEN_T5_DETERMINISTIC_ROUTE=1 for matched calibration"
            )
        from src.sigroute.expert.directed_teacher import (
            directed_reclaim_effective_strength,
            uniform_old_teacher_kd_term,
        )

        reference_slot, reference_b_prox = ctrl.assign_teacher(h_np)
        control_slot, _ = ctrl.assign_teacher_ungated(h_np)
        if not np.all(reference_slot >= 0) or not np.all(control_slot >= 0):
            raise RuntimeError(
                "ungated-KD requires a valid gated and top-old teacher for every sample"
            )

        device = labels.device
        mask = labels.ne(-100)
        safe = labels.clamp_min(0)
        reference_logits = self._dr_teacher_logits_for_slots(
            model, inputs, reference_slot, device,
        )
        reference_gold_logp = F.log_softmax(reference_logits.float(), dim=-1).gather(
            -1, safe.unsqueeze(-1),
        ).squeeze(-1)
        reference_gate = torch.ones(
            reference_slot.shape[0], device=device, dtype=torch.float32,
        )
        reference_b_prox_t = torch.from_numpy(reference_b_prox).to(device)
        control = getattr(self._dr_cfg, "control", "gated")
        if control == "ungated_kd_fixed_eta":
            # Fixed-eta ablation: skip the mean-matched calibration scalar
            # entirely (uniform coefficient of 1.0, eta applied downstream).
            strength = torch.ones((), device=device, dtype=reference_b_prox_t.dtype)
        else:
            strength = directed_reclaim_effective_strength(
                reference_gold_logp,
                mask,
                reference_gate,
                reference_b_prox_t,
                self._dr_cfg,
            ).detach()
        del reference_gold_logp

        if np.array_equal(control_slot, reference_slot):
            control_logits = reference_logits
        else:
            del reference_logits
            control_logits = self._dr_teacher_logits_for_slots(
                model, inputs, control_slot, device,
            )
        return uniform_old_teacher_kd_term(
            student_logits,
            control_logits,
            mask,
            strength,
            self._dr_cfg,
        )

    def _dr_first_token_ids(self, slot: int):
        """DR-v2 schema memory: first-token ids of teacher task ``slot``'s answers.

        In deployment these strings are recorded when task u finishes (a few
        bytes per task, same storage class as the signature). Here they are
        reconstructed from the task's train targets under
        ``$TBDPEN_T5_DR_SCHEMA_ROOT/<task>/train.json`` (Instances[].output).
        Cached per slot; returns a LongTensor or None (→ sample skipped).
        """
        cache = getattr(self, "_dr_schema_ids", None)
        if cache is None:
            cache = self._dr_schema_ids = {}
        if slot in cache:
            return cache[slot]
        ids = None
        try:
            import json as _json
            root = os.environ.get("TBDPEN_T5_DR_SCHEMA_ROOT", "")
            tok = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
            task = str(self.task_order[slot])
            path = os.path.join(root, task, "train.json")
            if root and tok is not None and os.path.exists(path):
                data = _json.load(open(path, encoding="utf-8-sig"))
                outs, seen = [], set()
                for inst in data.get("Instances", []):
                    o = str(inst.get("output", "")).strip()
                    if o and o not in seen:
                        seen.add(o)
                        outs.append(o)
                    if len(outs) >= 32:
                        break
                first = sorted({tok(o).input_ids[0] for o in outs if tok(o).input_ids})
                if len(first) >= 2:
                    ids = torch.tensor(first, dtype=torch.long)
            if self._dr_log_count < 8:
                print(f"[DR] schema slot={slot} task={task}: "
                      f"{'%d first-token ids' % ids.numel() if ids is not None else 'UNAVAILABLE'}")
        except Exception as e:  # never break training over schema issues
            print(f"[DR] schema load failed slot={slot}: {e}")
        cache[slot] = ids
        return ids

    # ── LoRA+ asymmetric learning rates ────────────────────────────────────
    def create_optimizer(self):
        if not (self.use_lora_plus and self.optimizer is None):
            return super().create_optimizer()
        lr = self.args.learning_rate
        lr_b = lr * self.lora_plus_lr_b_ratio
        groups = {"lora_A": [], "lora_B": [], "other": []}
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_A" in name:
                groups["lora_A"].append(p)
            elif "lora_B" in name:
                groups["lora_B"].append(p)
            else:
                groups["other"].append(p)
        param_groups = []
        if groups["lora_A"]:
            param_groups.append({"params": groups["lora_A"], "lr": lr, "weight_decay": self.args.weight_decay})
        if groups["lora_B"]:
            param_groups.append({"params": groups["lora_B"], "lr": lr_b, "weight_decay": self.args.weight_decay})
        if groups["other"]:
            param_groups.append({"params": groups["other"], "lr": lr, "weight_decay": self.args.weight_decay})
        if not param_groups:
            return super().create_optimizer()
        self.optimizer = torch.optim.AdamW(
            param_groups, lr=lr,
            betas=(self.args.adam_beta1, self.args.adam_beta2), eps=self.args.adam_epsilon,
        )
        print(f"[T5-SIGROUTE] LoRA+ optimizer: A={len(groups['lora_A'])}@{lr}, "
              f"B={len(groups['lora_B'])}@{lr_b}, other={len(groups['other'])}@{lr}")
        return self.optimizer
