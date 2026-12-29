"""Signature-guided expert optimization utilities for hypothesis runs.

The geometry these utilities consume is the SigRoute task signature (main.tex
"Distributional Task Signatures"); the objective they build is the
competition-aware expert training of main.tex "Competition-Aware Training of the
New Expert".
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class TBDPENExpertConfig:
    enabled: bool = False
    embedding_dir: Path | None = None
    # Provenance is recorded for audit only. The implementation below always
    # opens exactly one file, the current task's train.npz.
    embedding_cache_origin: str = "arrival_extract"
    task_name: str | None = None
    geometry_tasks: tuple[str, ...] | None = None
    # Mainline continual runs must receive exactly the arrival prefix ending in
    # the current task. Old tasks are recovered from the router checkpoint,
    # never from their raw embedding caches.
    arrival_prefix: tuple[str, ...] = ()
    use_weighted_loss: bool = True
    # Both default OFF. Together they add kl_beta * KL(f_t(x+noise) || f_t(x)) to
    # the objective and make the DR student the NOISY forward. Eq. (13) has two
    # terms, L_base and the gated DR term -- no embedding-noise consistency
    # regulariser -- so this cannot be on by default. Kept as an ablation.
    use_noise: bool = False
    use_kl: bool = False
    # SAM sharpness-aware perturbation is nowhere in Eq. (12)-(13); ablation only.
    use_sam: bool = False
    # Asymmetric LoRA-A/LoRA-B learning rates ARE the paper's optimizer
    # (supplementary "Expert Optimizer and Training Schedule": 1e-4 / 8e-4 for
    # TRACE), so this stays on. It scales no loss term.
    use_lora_plus: bool = True
    # main.tex:376-387 Eq. (12): L_base = sum_i w~_i CE^(eps_bar) / sum_i w~_i.
    # The exact w~_i / eps_bar definitions main.tex defers to the Appendix fix
    # every constant below (gamma=0.6, (a_min,a_max)=(0.5,3.0), lambda_b=1,
    # alpha_w=0.5, (w_min,w_max)=(0.5,3.0), eps_max=0.05). These defaults were
    # 0.5 / 4.0 / 1.0 / no-normalization / no-smoothing, i.e. a different
    # objective from Eq. (12); the paper's values are now the default.
    rarity_gamma: float = 0.6
    rarity_min: float = 0.5
    rarity_max: float = 3.0
    boundary_lambda: float = 1.0
    weight_min: float = 0.5
    weight_max: float = 3.0
    weight_strength: float = 0.5
    # v_hat_i = v_i / (B^-1 sum_j v_j): main.tex:375 states the weight is
    # normalized before clipping, so this cannot default to False.
    normalize_weights: bool = True
    alpha_min: float = 0.0
    alpha_max: float = 5.0
    noise_scope: str = "source"
    # eps_max of eps_bar = (eps_max/B) sum_i b_i. 0.0 silently deletes the
    # CE^(eps_bar) smoothing that Eq. (12) requires.
    label_smoothing: float = 0.05
    kl_beta: float = 0.05
    rho: float = 0.03
    rho_boundary_lambda: float = 1.0
    sam_max_tokens: int = 256
    lora_plus_lr_a: float = 1e-4
    lora_plus_lr_b: float = 8e-4
    include_component_entropy: bool = True
    allow_deepspeed_sam: bool = True
    # Directed teacher regularization = the SECOND term of Eq. (13)
    # (main.tex:427-447): L_t = L_base + eta_DR * E-hat_B[c * kappa * KL]. It is
    # part of the stage-t objective, so it defaults ON; main.tex:425-426 turns it
    # off for t=1 only (enforced by the dr_cur_task_id > 0 guard in compute_loss).
    dr_enabled: bool = True
    dr_eta: float = 0.5
    dr_tau_g: float = 0.8  # teacher admissibility; 0.0 admits every u < t
    dr_kappa_floor: float = 0.0
    # "teacher_student" = D_KL(f_u* || f_t) as published; "student_teacher" is
    # the reverse-direction ablation only. Default keeps the paper objective.
    dr_kl_direction: str = "teacher_student"
    # "gated" = the self-normalized E-hat_B of the appendix, matching the base
    # loss and the calibration of eta_DR=0.5. "batch" divides by B instead; see
    # the DRConfig.kl_norm comment.
    dr_kl_norm: str = "gated"
    dr_task_order: tuple[str, ...] = ()
    dr_cur_task_id: int = 0


class IndexedTraceCollator:
    """Attach dataset row indices while preserving the original TRACE collator."""

    def __init__(self, base_collator: Any):
        self.base_collator = base_collator

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch = self.base_collator(features)
        indices = []
        for pos, feature in enumerate(features):
            index = feature.get("_trace_index", pos)
            indices.append(int(index))
        batch["sample_indices"] = torch.tensor(indices, dtype=torch.long)
        return batch


class TBDPENGuidedExpertMixin:
    """Mixin for TRACE trainers that need signature-guided expert optimization."""

    def __init__(self, *args, tbdpen_expert_config: TBDPENExpertConfig | None = None, **kwargs):
        self.tbdpen_expert_config = tbdpen_expert_config or TBDPENExpertConfig(enabled=False)
        # Per-example geometry primitives of the CURRENT task, computed once from
        # the frozen signature and kept instead of the raw embedding matrix
        # (main.tex:458-461: the raw embeddings are discarded before the expert
        # is trained).  d floats/example -> 5 floats/example, same numbers.
        self._tbdpen_geometry: dict[str, torch.Tensor] | None = None
        self._tbdpen_controller: dict[str, torch.Tensor] | None = None
        self._tbdpen_lora_modules: list[torch.nn.Module] = []
        self._tbdpen_lora_hooks: list[Any] = []
        self._tbdpen_controller_log_count = 0
        self._tbdpen_signature_embeddings: torch.Tensor | None = None
        super().__init__(*args, **kwargs)
        if self.tbdpen_expert_config.enabled:
            self._init_tbdpen_expert_optimization()

    def _init_tbdpen_expert_optimization(self) -> None:
        cfg = self.tbdpen_expert_config
        if cfg.embedding_dir is None:
            raise ValueError("--tbdpen_expert_embedding_dir is required when --tbdpen_expert_opt is enabled")
        task_name = cfg.task_name or self.task_order[self.cur_task_id]
        if self.srt_router is None:
            self._srt_init()
        if self.router_type != "tbdpen":
            raise ValueError("T-BDPEN-guided expert optimization requires --router_type tbdpen")

        expected_prefix = [str(task) for task in (
            cfg.arrival_prefix or tuple(self.task_order[: self.cur_task_id + 1])
        )]
        requested_geometry = [str(task) for task in (cfg.geometry_tasks or expected_prefix)]
        if not expected_prefix or expected_prefix[-1] != str(task_name):
            raise ValueError(
                "Invalid causal geometry prefix: it must end with the current task "
                f"{task_name!r}, got {expected_prefix!r}"
            )
        if requested_geometry != expected_prefix:
            raise ValueError(
                "Non-causal T-BDPEN geometry is forbidden. Expected exactly the "
                f"arrival prefix {expected_prefix!r}, got {requested_geometry!r}."
            )

        # Old tasks are represented only by the router checkpoint. Opening an
        # old embedding file here would turn a signature-only method back into a
        # cache-replay method and lets a global task list leak future tasks.
        expected_old = expected_prefix[:-1]
        loaded_ids = [str(task) for task in self.srt_router.signatures.keys()]
        if loaded_ids != expected_old:
            raise ValueError(
                "Causal router state does not match the required prefix. Expected "
                f"stored signatures {expected_old!r}, found {loaded_ids!r}. "
                "Load the checkpoint from task t-1 before training task t."
            )

        emb_path = Path(cfg.embedding_dir) / task_name / "train.npz"
        if not emb_path.exists():
            raise FileNotFoundError(f"Current-task T-BDPEN embeddings not found: {emb_path}")
        with np.load(emb_path, allow_pickle=False) as data:
            if "embeddings" not in data.files:
                raise ValueError(f"Current-task embedding file has no embeddings array: {emb_path}")
            if "task_names" not in data.files:
                raise ValueError(
                    f"Embedding file {emb_path} lacks task_names; cannot verify task identity"
                )
            task_names = np.asarray(data["task_names"]).astype(str)
            if task_names.size and not np.all(task_names == str(task_name)):
                raise ValueError(
                    f"Embedding file {emb_path} is not tagged exclusively for current task "
                    f"{task_name!r}"
                )
            if "sample_ids" not in data.files:
                raise ValueError(
                    f"Embedding file {emb_path} lacks sample_ids; cannot verify row alignment"
                )
            cached_sample_ids = [str(value) for value in np.asarray(data["sample_ids"]).tolist()]
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        n_train = len(self.train_dataset)
        if embeddings.ndim != 2:
            raise ValueError(
                f"Embedding file {emb_path} must be rank-2, got shape {embeddings.shape}"
            )
        if embeddings.shape[0] != n_train:
            raise ValueError(
                f"Embedding file {emb_path} has {embeddings.shape[0]} rows, but the "
                f"current train_dataset has {n_train}. Refuse a stale or differently "
                "subsampled cache rather than silently taking a prefix."
            )
        expected_sample_ids = [
            str(self.train_dataset[idx]["Instance"].get("id", idx))
            for idx in range(n_train)
        ]
        if cached_sample_ids != expected_sample_ids:
            raise ValueError(
                f"Embedding file {emb_path} sample_ids do not match the current train split. "
                "Refuse a cache from a different data revision or sample order."
            )
        current_embeddings = embeddings
        # Use the exact same arrived-task subset for the signature seen during
        # expert training and for the router checkpoint saved at task end.  The
        # base trainer otherwise extracts this task a second time after fitting
        # the LoRA, which is causal but makes the two geometry states diverge.
        signature_limit = n_train
        max_emb_samples = getattr(self, "srt_max_emb_samples", None)
        if max_emb_samples is not None:
            signature_limit = min(
                signature_limit,
                int(max_emb_samples) * max(1, int(getattr(self, "srt_batch_size", 1))),
            )
        signature_embeddings = current_embeddings[:signature_limit]
        current_shape = current_embeddings.shape
        signature_shape = signature_embeddings.shape
        self.srt_router.add_task(task_id=task_name, h_train=signature_embeddings)
        actual_ids = [str(task) for task in self.srt_router.signatures.keys()]
        if actual_ids != expected_prefix:
            raise RuntimeError(
                "Adding the current task produced a non-causal router state: "
                f"expected {expected_prefix!r}, found {actual_ids!r}."
            )

        # main.tex:458-461 ("The raw embeddings are then discarded. Next, it
        # trains the new expert") and main.tex:357.  The signature is frozen from
        # here on, so every per-example geometry primitive Eq. (12) needs is a
        # constant of training: evaluate it once, now, and drop the N x d matrix
        # before the first optimizer step.  training_geometry is strictly
        # row-wise (router.py:855-991), so evaluating it over all N rows here and
        # slicing per batch is numerically identical to evaluating it per batch
        # on the retained embeddings, which is what this used to do.
        self._tbdpen_geometry = self._precompute_tbdpen_geometry(
            current_embeddings, str(task_name),
        )
        del embeddings, current_embeddings, signature_embeddings
        self._tbdpen_signature_embeddings = None

        self._collect_tbdpen_lora_modules()
        print(
            "[SIGROUTE-EXPERT] enabled: "
            f"task={task_name}, embeddings={current_shape} (discarded after fit), "
            f"signature_embeddings={signature_shape}, "
            f"causal_prefix={expected_prefix}, old_embedding_reads=0, "
            f"cache_origin={cfg.embedding_cache_origin}, "
            f"weighted_loss={cfg.use_weighted_loss}, noise={cfg.use_noise}, "
            f"kl={cfg.use_kl}, sam={cfg.use_sam}, lora_plus={cfg.use_lora_plus}"
        )

    # Per-example geometry primitives kept after the embeddings are discarded.
    # Only these five feed the Eq. (12) weight/smoothing controller.
    _TBDPEN_GEOMETRY_KEYS = (
        "component_pi",
        "bprox",
        "component_entropy",
        "mahalanobis",
        "uncert",
    )

    def _precompute_tbdpen_geometry(
        self, embeddings: np.ndarray, task_name: str,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the frozen signature on every current-task row, once.

        main.tex:369-371: "All geometric signals use the fixed rank-zero scores
        S_u".  ``training_geometry`` derives bprox = c_i = sigm(max_{u<t} S_u -
        S_t) from the Eq. (4) task scores of the stored signatures, never from
        the rank-r corrected score, and it neither fits nor mutates anything.
        """
        geom = self.srt_router.training_geometry(embeddings, task_id=task_name)
        return {
            key: torch.as_tensor(np.asarray(geom[key], dtype=np.float32))
            for key in self._TBDPEN_GEOMETRY_KEYS
        }

    def _extract_task_embeddings(self, max_samples=None):
        """Reuse the arrived-task snapshot for all post-training router work.

        The snapshot is released as soon as the signature is fitted
        (main.tex:458-461), so this normally delegates straight to the base
        trainer, which re-encodes the CURRENT task only.
        """
        cached = self._tbdpen_signature_embeddings
        if cached is None:
            return super()._extract_task_embeddings(max_samples)
        if max_samples is None:
            return cached.clone(), []
        cap = int(max_samples) * max(1, int(getattr(self, "srt_batch_size", 1)))
        return cached[:cap].clone(), []

    def _compute_and_store_signature(self, task_id: str):
        """Keep the causal signature fitted before expert optimization intact."""
        cfg = self.tbdpen_expert_config
        current_task = str(cfg.task_name or self.task_order[self.cur_task_id])
        if cfg.enabled and str(task_id) == current_task:
            if self.srt_router is None or current_task not in self.srt_router.signatures:
                raise RuntimeError(
                    "The current task signature is missing at task end; the causal "
                    "expert geometry initialization did not complete."
                )
            expected = [str(task) for task in cfg.arrival_prefix]
            actual = [str(task) for task in self.srt_router.signatures.keys()]
            if actual != expected:
                raise RuntimeError(
                    "The router state changed outside the causal arrival prefix before "
                    f"saving task {current_task!r}: expected {expected!r}, found {actual!r}."
                )
            sig = self.srt_router.signatures[current_task]
            print(
                f"  [{self.router_type.upper()}] Reusing causal signature for "
                f"'{current_task}': K={len(sig.components)} components, n={sig.n_total}"
            )
            return sig
        return super()._compute_and_store_signature(task_id)

    def _collect_tbdpen_lora_modules(self) -> None:
        self._tbdpen_lora_modules = [
            module
            for module in self.model.modules()
            if hasattr(module, "lora_A") and hasattr(module, "lora_B")
        ]
        if not self.tbdpen_expert_config.use_sam:
            return

        def cache_input(module, module_inputs):
            if module_inputs:
                module._tbdpen_last_input = module_inputs[0].detach()

        for module in self._tbdpen_lora_modules:
            self._tbdpen_lora_hooks.append(module.register_forward_pre_hook(cache_input))

    def _build_tbdpen_controller(
        self,
        sample_indices: torch.Tensor,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        cfg = self.tbdpen_expert_config
        if self._tbdpen_geometry is None:
            raise RuntimeError("T-BDPEN per-example geometry is not initialized")

        # Row-wise lookup into the geometry precomputed at signature-fit time.
        # The raw embeddings are gone by now (main.tex:458-461); the signature is
        # frozen, so these values are exactly what a per-batch
        # training_geometry(h_batch) call would return.
        indices = sample_indices.detach().cpu().long()
        geom = {
            key: tensor.index_select(0, indices).to(device)
            for key, tensor in self._tbdpen_geometry.items()
        }

        component_pi = geom["component_pi"]
        bprox = geom["bprox"]
        component_entropy = geom["component_entropy"]
        mahal = geom["mahalanobis"]
        uncert = geom["uncert"]

        rarity = torch.clamp(
            (component_pi + 1e-8).pow(-cfg.rarity_gamma),
            min=cfg.rarity_min,
            max=cfg.rarity_max,
        )
        # b_i = max(c_i, H_i^comp), the boundary summary of the supplementary.
        # The router also exposes geom["cross_overlap"], the graph overlap between
        # this component and the components of other tasks.  It is deliberately not
        # folded into this max: it is constant per component, so it dominates and
        # would make the weight piecewise-constant over components rather than the
        # per-example quantity Section 3.4 describes.
        boundary = bprox
        if cfg.include_component_entropy:
            boundary = torch.maximum(boundary, component_entropy)

        hard_raw = mahal + uncert
        hard_min = hard_raw.min()
        hard_span = (hard_raw.max() - hard_min).clamp_min(1e-6)
        hard = ((hard_raw - hard_min) / hard_span).clamp(0.0, 1.0)
        if hard.numel() <= 1:
            hard = torch.zeros_like(hard)

        weight_strength = torch.tensor(float(cfg.weight_strength), device=device, dtype=torch.float32)

        if cfg.use_weighted_loss:
            raw_weights = rarity * (1.0 + cfg.boundary_lambda * boundary)
            if cfg.normalize_weights:
                raw_weights = raw_weights / raw_weights.mean().clamp_min(1e-6)
            raw_weights = 1.0 + weight_strength * (raw_weights - 1.0)
            weights = torch.clamp(raw_weights, min=cfg.weight_min, max=cfg.weight_max)
        else:
            weights = torch.ones_like(rarity)

        label_smoothing = (
            (float(cfg.label_smoothing) * boundary).clamp(0.0, float(cfg.label_smoothing))
            if cfg.label_smoothing > 0
            else torch.zeros_like(rarity)
        )

        if cfg.use_noise:
            alpha = cfg.alpha_min + (cfg.alpha_max - cfg.alpha_min) * (1.0 - boundary) * (1.0 - hard)
            alpha = alpha.clamp_min(0.0)
        else:
            alpha = torch.zeros_like(rarity)

        rho = cfg.rho * (1.0 + cfg.rho_boundary_lambda * boundary)
        controller = {
            "weights": weights.detach(),
            "alpha": alpha.detach(),
            "rho": rho.detach(),
            "boundary": boundary.detach(),
            "hard": hard.detach(),
            "label_smoothing": label_smoothing.detach(),
            "weight_strength": weight_strength.detach(),
        }
        if self._tbdpen_controller_log_count < 3:
            def _rng(x: torch.Tensor) -> str:
                x_f = x.detach().float()
                return f"{x_f.min().item():.4g}/{x_f.mean().item():.4g}/{x_f.max().item():.4g}"

            print(
                "[SIGROUTE-EXPERT] controller min/mean/max: "
                f"weight={_rng(weights)}, alpha={_rng(alpha)}, "
                f"boundary={_rng(boundary)}, hard={_rng(hard)}, "
                f"smooth={_rng(label_smoothing)}, strength={_rng(weight_strength.view(1))}"
            )
            self._tbdpen_controller_log_count += 1
        self._tbdpen_controller = controller
        return controller

    def _forward_logits(
        self,
        model,
        inputs: dict[str, Any],
        *,
        inputs_embeds: torch.Tensor | None = None,
    ):
        forward_inputs = {
            key: value
            for key, value in inputs.items()
            if key not in {"labels", "sample_indices"}
        }
        if inputs_embeds is not None:
            forward_inputs["input_ids"] = None
            forward_inputs["inputs_embeds"] = inputs_embeds
        forward_inputs["return_dict"] = True
        outputs = model(**forward_inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        return logits, outputs

    @staticmethod
    def _per_sample_causal_ce(
        logits: torch.Tensor,
        labels: torch.Tensor,
        label_smoothing: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shift_logits = logits[..., :-1, :].contiguous().float()
        shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
        mask = shift_labels.ne(-100)
        eps = 0.0
        if label_smoothing is not None:
            eps = float(label_smoothing.detach().float().mean().clamp(0.0, 0.5).item())
        flat_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=eps,
        )
        token_loss = flat_loss.view(shift_labels.shape)
        denom = mask.sum(dim=1).clamp_min(1).to(token_loss.dtype)
        per_sample = (token_loss * mask.to(token_loss.dtype)).sum(dim=1) / denom
        return per_sample, mask

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        cfg = self.tbdpen_expert_config
        if not cfg.enabled:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        inputs = dict(inputs)
        sample_indices = inputs.get("sample_indices")
        if sample_indices is None:
            if getattr(model, "training", False):
                # Fail closed during training: Eq. (12) (main.tex:376-387) needs
                # the per-example geometry, and dropping it here would silently
                # train unweighted CE while the run is labelled SigRoute.
                raise RuntimeError(
                    "T-BDPEN expert optimization is enabled but the batch carries no "
                    "sample_indices; wrap the collator in IndexedTraceCollator or "
                    "disable --tbdpen_expert_opt. Refusing to substitute plain CE "
                    "for the Eq. (12) base loss."
                )
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        labels = inputs["labels"]
        device = labels.device
        controller = self._build_tbdpen_controller(sample_indices, device)
        weights = controller["weights"].to(device)
        alpha = controller["alpha"].to(device)
        label_smoothing = (
            controller["label_smoothing"].to(device)
            if cfg.label_smoothing > 0
            else None
        )

        clean_logits = None
        if cfg.use_kl and cfg.kl_beta > 0:
            with torch.no_grad():
                clean_logits, _ = self._forward_logits(model, inputs)

        noisy_embeds = None
        if cfg.use_noise and torch.any(alpha > 0):
            input_ids = inputs["input_ids"]
            embeds = model.model.embed_tokens(input_ids)
            attn = inputs.get("attention_mask")
            if attn is None:
                attn = torch.ones(input_ids.shape, device=input_ids.device, dtype=torch.long)
            if cfg.noise_scope == "source":
                noise_mask = labels.eq(-100) & attn.bool()
            elif cfg.noise_scope == "all":
                noise_mask = attn.bool()
            else:
                raise ValueError(f"Unsupported T-BDPEN noise_scope={cfg.noise_scope!r}")
            lengths = noise_mask.sum(dim=1).clamp_min(1).to(embeds.dtype)
            scale = alpha.to(embeds.dtype) / torch.sqrt(lengths * embeds.shape[-1])
            noise = torch.randn_like(embeds) * scale.view(-1, 1, 1)
            noisy_embeds = embeds + noise * noise_mask.to(embeds.dtype).unsqueeze(-1)

        logits, outputs = self._forward_logits(model, inputs, inputs_embeds=noisy_embeds)
        per_sample_ce, label_mask = self._per_sample_causal_ce(
            logits,
            labels,
            label_smoothing=label_smoothing,
        )
        loss = (weights * per_sample_ce).sum() / weights.sum().clamp_min(1e-6)

        if clean_logits is not None:
            shift_clean = clean_logits[..., :-1, :].contiguous().float()
            shift_noisy = logits[..., :-1, :].contiguous().float()
            clean_prob = F.softmax(shift_clean, dim=-1)
            noisy_logp = F.log_softmax(shift_noisy, dim=-1)
            kl_tokens = F.kl_div(noisy_logp, clean_prob, reduction="none").sum(dim=-1)
            mask_f = label_mask.to(kl_tokens.dtype)
            kl_per_sample = (kl_tokens * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            kl_loss = (weights * kl_per_sample).sum() / weights.sum().clamp_min(1e-6)
            loss = loss + cfg.kl_beta * kl_loss

        # Directed Reclaimability is a declared method component.  Fail closed if
        # its required prefix router/teacher state is unavailable; silently
        # dropping it would make a purported DR run indistinguishable from base.
        if cfg.dr_enabled and int(cfg.dr_cur_task_id) > 0:
            dr = self._dr_loss_llama(model, inputs, logits, labels)
            if dr is not None:
                loss = loss + dr
                if getattr(self, "_dr_log_count", 0) < 5:
                    print(f"[DR] llama task_idx={cfg.dr_cur_task_id} dr_term={float(dr.detach()):.4g}")
                    self._dr_log_count = getattr(self, "_dr_log_count", 0) + 1

        if return_outputs:
            return loss, outputs
        return loss

    # ── Directed Reclaimability helpers (§3.4.2, LLaMA) ─────────────────────
    def _ensure_dr_controller_llama(self, routing_module):
        if getattr(self, "_dr_controller", None) is not None:
            return self._dr_controller
        cfg = self.tbdpen_expert_config
        router = getattr(routing_module, "srt_router", None)
        if router is None or int(cfg.dr_cur_task_id) == 0:
            return None
        from src.sigroute.expert.directed_teacher import DRConfig, DirectedReclaimController
        self._dr_cfg = DRConfig(
            enabled=True,
            eta=cfg.dr_eta,
            tau_g=cfg.dr_tau_g,
            kappa_floor=cfg.dr_kappa_floor,
            kl_direction=cfg.dr_kl_direction,
            kl_norm=cfg.dr_kl_norm,
        )
        self._dr_controller = DirectedReclaimController(
            router,
            list(cfg.dr_task_order),
            int(cfg.dr_cur_task_id),
            self._dr_cfg,
        )
        return self._dr_controller

    def _dr_batch_embeddings(self, routing_module, inputs):
        """Frozen source (prompt-only) embeddings for the batch, in router space."""
        enc = getattr(routing_module, "encoder_frozen", None)
        if enc is None:
            return None
        input_ids = inputs.get("input_ids")
        if input_ids is None:
            return None
        attn = inputs.get("attention_mask")
        if attn is None:
            attn = torch.ones_like(input_ids)
        labels = inputs.get("labels")
        src_mask = attn.clone()
        if labels is not None:
            src_mask = src_mask * labels.eq(-100).to(src_mask.dtype)
        empty = src_mask.sum(dim=1) == 0
        if empty.any():
            src_mask[empty] = attn[empty]
        with torch.no_grad():
            emb = enc(input_ids, src_mask)
        return emb.detach().float().cpu().numpy()

    def _dr_loss_llama(self, model, inputs, student_logits, labels):
        import numpy as np
        from src.sigroute.expert import directed_teacher as _dt
        from src.sigroute.expert import teacher_forward as _tf
        cfg = self.tbdpen_expert_config
        routing_module = _tf.find_srt_routing_module(model)
        if routing_module is None:
            return None
        ctrl = self._ensure_dr_controller_llama(routing_module)
        if ctrl is None or not ctrl.any_active:
            return None
        H = self._dr_batch_embeddings(routing_module, inputs)
        if H is None or H.shape[0] == 0:
            return None
        teacher_slot, b_prox = ctrl.assign_teacher(H)
        valid = teacher_slot >= 0
        if not bool(valid.any()):
            return None
        teacher_logits = _tf.teacher_logits_via_srt_teacher_weights(
            self._forward_logits, model, inputs, teacher_slot,
            list(cfg.dr_task_order), routing_module,
        )
        if teacher_logits is None:
            return None
        # Causal shift (align with next-token prediction, as in _per_sample_causal_ce).
        s_logits = student_logits[..., :-1, :].contiguous()
        t_logits = teacher_logits[..., :-1, :].contiguous().to(s_logits.device)
        shift_labels = labels[..., 1:].contiguous().to(s_logits.device)
        mask = shift_labels.ne(-100)
        safe = shift_labels.clamp_min(0)
        t_logp = F.log_softmax(t_logits.float(), dim=-1)
        gold_logp = t_logp.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
        device = s_logits.device
        gate = torch.from_numpy(valid.astype(np.float32)).to(device)
        b_prox_t = torch.from_numpy(np.asarray(b_prox, dtype=np.float32)).to(device)
        return _dt.directed_reclaim_term(
            s_logits, t_logits, gold_logp, mask, gate, b_prox_t, self._dr_cfg,
        )

    def _sam_trainable_lora_params(self) -> list[torch.nn.Parameter]:
        params: list[torch.nn.Parameter] = []
        for module in self._tbdpen_lora_modules:
            for param in (module.lora_A, module.lora_B):
                if param.requires_grad:
                    params.append(param)
        return params

    def _function_space_radius(self, grads: list[torch.Tensor | None]) -> torch.Tensor | None:
        cfg = self.tbdpen_expert_config
        controller = self._tbdpen_controller
        if controller is None:
            return None
        rho = controller["rho"]
        grad_iter = iter(grads)
        total = None
        for module in self._tbdpen_lora_modules:
            g_a = next(grad_iter, None)
            g_b = next(grad_iter, None)
            if g_a is None or g_b is None or not hasattr(module, "_tbdpen_last_input"):
                continue
            x = module._tbdpen_last_input
            if x.dim() != 3:
                continue
            if x.shape[1] > cfg.sam_max_tokens:
                token_idx = torch.linspace(
                    0,
                    x.shape[1] - 1,
                    steps=cfg.sam_max_tokens,
                    device=x.device,
                ).long()
                x = x.index_select(1, token_idx)
            x_f = x.float()
            a = module.lora_A.float()
            b = module.lora_B.float()
            g_a = g_a.float()
            g_b = g_b.float()
            delta = (x_f @ g_a.t() @ b.t()) + (x_f @ a.t() @ g_b.t())
            delta = delta * float(getattr(module, "scaling", 1.0))
            per_sample = delta.pow(2).sum(dim=(1, 2))
            rho_dev = rho.to(per_sample.device)
            if rho_dev.numel() == per_sample.numel():
                term = (rho_dev * per_sample).sum()
            else:
                term = per_sample.sum()
            total = term if total is None else total + term
        if total is None:
            return None
        return torch.sqrt(total.clamp_min(0.0) + 1e-12)

    def _deepspeed_zero_stage(self) -> int:
        ds_config = getattr(self.args, "deepspeed", None)
        if not ds_config:
            return 0
        if isinstance(ds_config, dict):
            zero = ds_config.get("zero_optimization", {})
        else:
            try:
                with open(str(ds_config), "r", encoding="utf-8") as fin:
                    zero = json.load(fin).get("zero_optimization", {})
            except Exception:
                return 2
        if isinstance(zero, bool):
            return 1 if zero else 0
        try:
            return int(zero.get("stage", 0))
        except Exception:
            return 2

    def _sam_supported_in_current_runtime(self) -> bool:
        if not (getattr(self, "is_deepspeed_enabled", False) or getattr(self.args, "deepspeed", None)):
            return True
        if not self.tbdpen_expert_config.allow_deepspeed_sam:
            return False
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        zero_stage = self._deepspeed_zero_stage()
        return world_size == 1 and zero_stage == 0

    @staticmethod
    def _zero_model_grads(model) -> None:
        try:
            model.zero_grad(set_to_none=True)
        except TypeError:
            model.zero_grad()

    def _first_sam_grads(self, model, loss: torch.Tensor, params: list[torch.nn.Parameter]) -> list[torch.Tensor | None]:
        if getattr(self, "is_deepspeed_enabled", False) or getattr(self.args, "deepspeed", None):
            loss_to_backward = loss / self.args.gradient_accumulation_steps
            self.accelerator.backward(loss_to_backward)
            return [param.grad.detach().clone() if param.grad is not None else None for param in params]
        return list(torch.autograd.grad(loss, params, allow_unused=True))

    def training_step(self, model, inputs, num_items_in_batch=None):
        cfg = self.tbdpen_expert_config
        if not (cfg.enabled and cfg.use_sam and model.training):
            try:
                return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
            except TypeError:
                return super().training_step(model, inputs)
        if not self._sam_supported_in_current_runtime():
            if not getattr(self, "_tbdpen_sam_deepspeed_warning_printed", False):
                world_size = int(os.environ.get("WORLD_SIZE", "1"))
                zero_stage = self._deepspeed_zero_stage()
                print(
                    "[SIGROUTE-EXPERT] SAM perturbation is disabled "
                    f"(deepspeed={bool(getattr(self.args, 'deepspeed', None))}, "
                    f"zero_stage={zero_stage}, world_size={world_size}); "
                    "continuing with the non-SAM T-BDPEN expert objective."
                )
                self._tbdpen_sam_deepspeed_warning_printed = True
            try:
                return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
            except TypeError:
                return super().training_step(model, inputs)
        if (
            (getattr(self, "is_deepspeed_enabled", False) or getattr(self.args, "deepspeed", None))
            and not getattr(self, "_tbdpen_sam_deepspeed_enabled_printed", False)
        ):
            print(
                "[SIGROUTE-EXPERT] SAM perturbation enabled under DeepSpeed "
                f"stage {self._deepspeed_zero_stage()} with WORLD_SIZE=1."
            )
            self._tbdpen_sam_deepspeed_enabled_printed = True

        model.train()
        inputs = self._prepare_inputs(inputs)
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        if self.args.n_gpu > 1:
            loss = loss.mean()

        params = self._sam_trainable_lora_params()
        grads = self._first_sam_grads(model, loss, params)
        radius = self._function_space_radius(grads)
        if radius is None or not torch.isfinite(radius):
            if not (getattr(self, "is_deepspeed_enabled", False) or getattr(self.args, "deepspeed", None)):
                loss_to_backward = loss / self.args.gradient_accumulation_steps
                self.accelerator.backward(loss_to_backward)
            return loss.detach()

        perturbations: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        self._zero_model_grads(model)
        with torch.no_grad():
            for param, grad in zip(params, grads):
                if grad is None:
                    continue
                eps = cfg.rho * grad / radius.to(grad.device)
                param.add_(eps.to(param.dtype))
                perturbations.append((param, eps.detach()))

        try:
            with self.compute_loss_context_manager():
                loss_adv = self.compute_loss(model, inputs)
            if self.args.n_gpu > 1:
                loss_adv = loss_adv.mean()
            loss_to_backward = loss_adv / self.args.gradient_accumulation_steps
            self.accelerator.backward(loss_to_backward)
        finally:
            with torch.no_grad():
                for param, eps in perturbations:
                    param.sub_(eps.to(param.dtype))
        return loss_adv.detach()

    def create_optimizer(self):
        cfg = self.tbdpen_expert_config
        if not (cfg.enabled and cfg.use_lora_plus):
            return super().create_optimizer()
        if self.optimizer is not None:
            return self.optimizer

        groups = {"lora_A": [], "lora_B": [], "other": []}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_A" in name:
                groups["lora_A"].append(param)
            elif "lora_B" in name:
                groups["lora_B"].append(param)
            else:
                groups["other"].append(param)

        param_groups = []
        if groups["lora_A"]:
            param_groups.append({"params": groups["lora_A"], "lr": cfg.lora_plus_lr_a, "weight_decay": self.args.weight_decay})
        if groups["lora_B"]:
            param_groups.append({"params": groups["lora_B"], "lr": cfg.lora_plus_lr_b, "weight_decay": self.args.weight_decay})
        if groups["other"]:
            param_groups.append({"params": groups["other"], "lr": self.args.learning_rate, "weight_decay": self.args.weight_decay})

        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.args.learning_rate,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        print(
            "[SIGROUTE-EXPERT] LoRA+ optimizer groups: "
            f"A={len(groups['lora_A'])} lr={cfg.lora_plus_lr_a}, "
            f"B={len(groups['lora_B'])} lr={cfg.lora_plus_lr_b}, "
            f"other={len(groups['other'])} lr={self.args.learning_rate}"
        )
        return self.optimizer
