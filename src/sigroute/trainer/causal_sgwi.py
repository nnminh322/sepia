# coding=utf-8
"""
SigRoute causal trainer for the LLaMA backbone (decoder-only counterpart of
``src/sigroute/trainer/seq2seq.py``).

Per task it fits one distributional task signature in the frozen-backbone
embedding space, wires the router into the decoder for hard one-hot routing at
inference, and optionally warm-initializes the new LoRA expert from the previous
ones.  Which router it builds is chosen by ``router_type``:

  * ``"tbdpen"`` (DEFAULT, and the value that went into every recorded run hash)
    -> :class:`TBDPENRouter`, the SigRoute router of main.tex: Student-t mixture
    signatures plus the closed-form low-rank copula correction.
  * ``"sepia"`` -> :class:`SEPIARouter`, the superseded learned-residual router
    kept for the ablation only (see ``src/sigroute/router/legacy_sepia.py``).

The warm-init step (``sgwi``) has no counterpart in the paper; it is an
optional initialization heuristic, off the described method path.

Hard routing at inference: exactly one frozen expert is activated per query.
"""

import copy
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from transformers import Trainer

from src.sigroute.backbone.route_extractor import (
    build_superni_source_prompt,
    extract_route_embeddings_from_texts,
    resolve_srt_profile,
)
from src.sigroute.router.legacy_sepia import SEPIARouter
from src.sigroute.router.router import TBDPENRouter
from src.sigroute.evaluation.metrics_text import compute_metrics


class SRTSGWITrainer(Trainer):
    """
    Trainer with SigRoute signature routing + optional legacy warm-initialization.

    Extra constructor args vs Trainer:
        cur_task_id         (int)  : 0-based index of current task in task_order
        task_order          (list) : full CL task sequence
        sgwi                (bool) : enable legacy warm-init (default False).
                                     main.tex:458-463 is the whole stage-t
                                     procedure (fit signature -> train f_t ->
                                     freeze); no warm-initialization appears
                                     anywhere in it, so this is opt-in only.
        srt_K_components    (int)  : K mixture components per signature (default 3)
        srt_shrinkage       (str)  : 'ss_diag' | 'ridge' | 'lw' (default 'ss_diag')
        srt_max_emb_samples (int)  : max batches for embedding extraction (default 500)
        srt_load_path       (str)  : dir containing sepia_stats.npz
        residual_lr         (float): learning rate for residual scorer (default 1e-3)
        residual_epochs     (int)  : epochs for residual training (default 5)
        lambda_anchor       (float): anchor preservation loss weight (default 0.5)
        eta_boundary        (float): boundary loss weight (default 0.5)
        n_confident        (int)  : pseudo-confident samples per component (default 50)
        n_boundary          (int)  : pseudo-boundary samples per pair (default 100)
        router_mode        (str)  : TBDPENRouter scoring mode override; None resolves
                                     from env TBDPEN_ROUTER_MODE (default 'copula' =
                                     SigRoute closed-form router; 'full' = abandoned
                                     learned residual-MLP router, ablation only)
        copula_rank         (int)  : low-rank Gaussian-copula correction rank; env
                                     TBDPEN_COPULA_RANK overrides (default 8)

        # In-training evaluation (best-model selection)
        dev_samples         (list) : raw dev sample dicts for RougeL eval
        tokenizer           : tokenizer for encoding prompts + decoding preds
        max_source_length   (int)  : truncation length for prompts
        max_new_tokens     (int)  : max tokens to generate per example
        eval_batch_size     (int)  : batch size for generation during evaluate()
    """

    def __init__(
        self,
        model,
        args,
        train_dataset,
        cur_task_id: int,
        task_order: List[str],
        # main.tex:458-463 lists the entire stage-t procedure and contains no
        # warm-initialization step, so the paper's default is OFF.
        sgwi: bool = False,
        srt_shrinkage: str = "ss_diag",
        srt_max_emb_samples: int = 2000,
        srt_load_path: Optional[str] = None,
        srt_skip_forward: bool = False,
        srt_pca_components: Optional[int] = None,
        srt_profile: str = "runtime_llama",
        # Signature / residual-router settings
        srt_K_components: int = 5,   # K_max, per supplementary App B.2
        residual_lr: float = 1e-3,
        residual_epochs: int = 5,
        lambda_anchor: float = 0.5,
        eta_boundary: float = 0.5,
        n_confident: int = 50,
        n_boundary: int = 100,
        boundary_thresh: float = 1.0,
        router_type: str = "tbdpen",
        til_degradation: bool = False,  # ablation only; the paper has no such switch
        topology_k: int = 4,
        boundary_condition_max: float = 1e6,
        energy_hidden: int = 128,
        router_mode: Optional[str] = None,
        copula_rank: int = 8,
        # ── in-training evaluation ──
        dev_samples: Optional[List[dict]] = None,
        tokenizer: Any = None,
        max_source_length: int = 1024,
        max_new_tokens: int = 50,
        eval_batch_size: int = 4,
        **kwargs,
    ):
        super().__init__(model=model, args=args, train_dataset=train_dataset, **kwargs)
        self.cur_task_id = cur_task_id
        self.task_order = task_order
        # TrainingArguments.seed is the single run seed passed by the shell.
        # Use it for both mixture partitioning and the dedicated residual RNG,
        # so changing --seed creates an end-to-end independent run.
        self.router_seed = int(getattr(args, "seed", 42))
        self.sgwi = sgwi
        self.router_type = router_type.lower()
        if srt_shrinkage is None:
            srt_shrinkage = "ss_diag" if self.router_type == "tbdpen" else "ridge"
        if self.router_type == "sepia" and srt_shrinkage == "ss_diag":
            raise ValueError(
                "ss_diag shrinkage is implemented only by TBDPENRouter; "
                "legacy SEPIARouter requires ridge or lw"
            )
        self.srt_shrinkage = srt_shrinkage
        self.srt_max_emb_samples = srt_max_emb_samples
        self.srt_load_path = srt_load_path
        self.srt_skip_forward = srt_skip_forward
        self.srt_pca_components = srt_pca_components
        self.srt_profile = srt_profile

        # Signature / residual-router settings
        self.srt_K_components = srt_K_components
        self.residual_lr = residual_lr
        self.residual_epochs = residual_epochs
        self.lambda_anchor = lambda_anchor
        self.eta_boundary = eta_boundary
        self.n_confident = n_confident
        self.n_boundary = n_boundary
        self.boundary_thresh = boundary_thresh
        self.til_degradation = til_degradation
        self.topology_k = topology_k
        self.boundary_condition_max = boundary_condition_max
        self.energy_hidden = energy_hidden

        # SigRoute closed-form copula router (default) vs the abandoned
        # learned residual-MLP router ("full"), kept for ablation
        # reproduction. Mirrors the T5 path's TBDPEN_T5_ROUTER_MODE default.
        self.router_mode = (
            router_mode
            if router_mode is not None
            else os.environ.get("TBDPEN_ROUTER_MODE", "copula")
        )
        self.copula_rank = int(os.environ.get("TBDPEN_COPULA_RANK", copula_rank))

        self.srt_router: Optional[nn.Module] = None
        # ── best-model tracking ──
        self.dev_samples = dev_samples or []
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_new_tokens = max_new_tokens
        self.eval_batch_size = eval_batch_size
        self.srt_batch_size = max(1, eval_batch_size)
        self._best_eval_rougeL: float = -1.0
        self._best_lora_A_state: Optional[Dict[str, torch.Tensor]] = None
        self._best_lora_B_state: Optional[Dict[str, torch.Tensor]] = None

        self._srt_init()

    # ─────────────────────────────────────────────────────────────────────────
    # In-training evaluation (generation-based RougeL)
    # ─────────────────────────────────────────────────────────────────────────

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        """
        Override Trainer.evaluate() to run generation-based RougeL eval.
        Tracks best checkpoint in-memory.
        """
        if not self.dev_samples or self.tokenizer is None:
            return {}

        model = self.model
        model.eval()
        core = getattr(model, "model", None)
        prev_use_srt = getattr(core, "use_srt_routing", False) if core is not None else False
        if core is not None:
            # During current-task dev eval: slot 0 only (no signature routing)
            core.use_srt_routing = False
        device = next(model.parameters()).device
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

        predictions: List[str] = []
        references: List[str] = []

        n_batches = math.ceil(len(self.dev_samples) / self.eval_batch_size)
        step = self.state.global_step
        try:
            for start in tqdm(
                range(0, len(self.dev_samples), self.eval_batch_size),
                total=n_batches,
                desc=f"Eval @ step {step}",
                leave=False,
            ):
                batch = self.dev_samples[start: start + self.eval_batch_size]
                prompts = [
                    s["Instance"]["instruction"].format(s["Instance"]["sentence"])
                    for s in batch
                ]
                refs = [s["Instance"]["label"] for s in batch]

                encoded = self.tokenizer(
                    prompts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_source_length,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                input_length = encoded["input_ids"].shape[1]

                gen_cfg = copy.deepcopy(model.generation_config)
                gen_cfg.max_length = None
                gen_cfg.do_sample = False
                gen_cfg.num_beams = 1
                gen_cfg.temperature = None
                gen_cfg.top_p = None
                gen_cfg.top_k = None
                gen_cfg.pad_token_id = pad_id
                gen_cfg.eos_token_id = self.tokenizer.eos_token_id
                gen_cfg.bos_token_id = self.tokenizer.bos_token_id
                gen_cfg.max_new_tokens = self.max_new_tokens

                with torch.no_grad():
                    generated = model.generate(
                        input_ids=encoded["input_ids"],
                        input_ids_wo_label=encoded["input_ids"],
                        attention_mask=encoded["attention_mask"],
                        generation_config=gen_cfg,
                    )

                for gen_ids, ref in zip(generated, refs):
                    pred = self.tokenizer.decode(
                        gen_ids[input_length:],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True,
                    ).strip()
                    predictions.append(pred)
                    references.append(ref.strip())
        finally:
            if core is not None:
                core.use_srt_routing = prev_use_srt
            model.train()

        rouge_l = compute_metrics(predictions, references)["eval_rougeL"]
        metrics = {f"{metric_key_prefix}_rougeL": round(rouge_l, 4)}

        if rouge_l > self._best_eval_rougeL:
            self._best_eval_rougeL = rouge_l
            self._best_lora_A_state = {
                k: v.detach().clone().cpu()
                for k, v in self.model.named_parameters()
                if "lora_A" in k and "previous_lora_weights" not in k
            }
            self._best_lora_B_state = {
                k: v.detach().clone().cpu()
                for k, v in self.model.named_parameters()
                if "lora_B" in k and "previous_lora_weights" not in k
            }
            print(
                f"  [EVAL] ★ New best eval_rougeL={rouge_l:.4f} "
                f"(step={self.state.global_step}) — snapshot saved in memory"
            )
        else:
            print(f"  [EVAL] eval_rougeL={rouge_l:.4f} (best={self._best_eval_rougeL:.4f})")

        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics
        )
        return metrics

    def restore_best_model(self) -> float:
        """
        Restore in-memory best checkpoint weights into the live model.
        """
        if self._best_lora_A_state is None:
            print("  [EVAL] No best checkpoint found (eval never ran?). Using final model.")
            return self._best_eval_rougeL

        restored = 0
        for name, param in self.model.named_parameters():
            if name in self._best_lora_A_state:
                param.data.copy_(self._best_lora_A_state[name].to(param.device))
                restored += 1
            elif name in self._best_lora_B_state:
                param.data.copy_(self._best_lora_B_state[name].to(param.device))
                restored += 1

        print(
            f"  [EVAL] Restored best model (eval_rougeL={self._best_eval_rougeL:.4f}, "
            f"{restored} tensors)"
        )
        return self._best_eval_rougeL

    # ─────────────────────────────────────────────────────────────────────────
    # Router initialization
    # ─────────────────────────────────────────────────────────────────────────

    def _srt_init(self):
        if self.srt_router is not None:
            return

        # Get embedding dimension from model
        try:
            d = self.model.config.hidden_size
        except Exception:
            d = 4096  # LLaMA-2-7b default

        print(
            f"[SIGROUTE-WARMINIT] router_mode={self.router_mode!r} "
            f"(copula_rank={self.copula_rank}) for router_type={self.router_type!r}"
        )

        if self.router_type == "tbdpen":
            self.srt_router = TBDPENRouter(
                d=d,
                K=self.srt_K_components,
                shrinkage=self.srt_shrinkage,
                til_degradation=self.til_degradation,
                topology_k=self.topology_k,
                boundary_thresh=self.boundary_thresh,
                boundary_condition_max=self.boundary_condition_max,
                residual_hidden=self.energy_hidden,
                residual_lr=self.residual_lr,
                residual_epochs=self.residual_epochs,
                eta_boundary=self.eta_boundary,
                n_confident=self.n_confident,
                n_boundary=self.n_boundary,
                partition_seed=self.router_seed,
                router_mode=self.router_mode,
                copula_rank=self.copula_rank,
            )
        elif self.router_type == "sepia":
            self.srt_router = SEPIARouter(
                d=d,
                K=self.srt_K_components,
                shrinkage=self.srt_shrinkage,
                residual_lr=self.residual_lr,
                residual_epochs=self.residual_epochs,
                lambda_anchor=self.lambda_anchor,
                eta_boundary=self.eta_boundary,
                n_confident=self.n_confident,
                n_boundary=self.n_boundary,
                boundary_thresh=self.boundary_thresh,
                partition_seed=self.router_seed,
            )
        else:
            raise ValueError(f"Unknown router_type={self.router_type!r}; expected 'tbdpen' or 'sepia'")

        if self.srt_load_path is not None:
            self.load_srt_signatures(self.srt_load_path, wire_model=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Pre-training: legacy warm-init (not in the paper)
    # ─────────────────────────────────────────────────────────────────────────

    def get_reg_matrix(self):
        """
        Called BEFORE trainer.train().

        Task 0  → nothing (no prior adapters).
        Task >0 → legacy warm-init if self.sgwi else no-op.

        Warm-init uses the router's anchor posteriors (p_0) for Mahalanobis
            softmax weights.
        """
        if self.cur_task_id == 0:
            print("[SIGROUTE-WARMINIT] Task 0: no prior adapters, skipping warm-init.")
            return

        if not self.sgwi:
            print(f"[SIGROUTE-WARMINIT] Task {self.cur_task_id}: sgwi=False → full_lora mode.")
            return

        print(f"[SIGROUTE-WARMINIT] Task {self.cur_task_id}: computing {self.router_type.upper()} anchor weights for warm-init…")
        srt_weights = self._compute_sgwi_weights()
        if not srt_weights:
            print(f"[SIGROUTE-WARMINIT] No {self.router_type.upper()} anchor weights available. Skipping warm-init.")
            return

        print(f"[SIGROUTE-WARMINIT] {self.router_type.upper()} anchor weights: {srt_weights}")
        self._sgwi_init_a(srt_weights)
        self._fuse_past_lora_adapters(srt_weights)

    # ─────────────────────────────────────────────────────────────────────────
    # Post-training: task signature + residual training
    # ─────────────────────────────────────────────────────────────────────────

    def on_task_end(self, task_id: str):
        """Called AFTER trainer.train(): fit the task signature + train residual."""
        self._compute_and_store_signature(task_id)

        # ── Residual scorer (ablation router only) ─────────────────────────
        # main.tex:357/:458-461: once the signature is fitted the raw embeddings
        # are discarded and only the frozen signature is retained.  The paper's
        # closed-form router has no gradient-trained parameters, and
        # optimize_residual returns immediately for router_mode in
        # {copula, score} (router.py:1043-1048), so re-encoding the task here
        # would materialize an N x d matrix that nothing reads.  Only the
        # abandoned learned-residual router ('full'/'residual') needs it.
        # The legacy SEPIARouter has no router_mode and always trains a residual,
        # so it keeps the re-encode; only the closed-form TBDPEN modes skip it.
        closed_form = (
            self.router_type == "tbdpen"
            and getattr(self.srt_router, "router_mode", "") in ("copula", "score")
        )
        h_current_np = None
        if not closed_form:
            h_current, _ = self._extract_task_embeddings(self.srt_max_emb_samples)
            if h_current.shape[0] > 0:
                h_current_np = h_current.float().cpu().numpy()
            del h_current

        # Isolate router randomness from however much RNG the expert optimizer
        # consumed.  The per-task offset mirrors the T5 implementation and
        # makes matched branches reproducible for a given run seed.
        residual_seed = self.router_seed + self.cur_task_id
        self.srt_router.rng = np.random.default_rng(residual_seed)
        router_device = self.srt_router.dev
        fork_devices = []
        if router_device.type == "cuda":
            fork_devices = [
                router_device.index
                if router_device.index is not None
                else torch.cuda.current_device()
            ]
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(residual_seed)
            residual_metrics = self.srt_router.optimize_residual(
                h_current=h_current_np,
                current_task_id=task_id,
            )
        if residual_metrics:
            print(
            f"  [{self.router_type.upper()}] Energy training: loss={residual_metrics.get('residual_loss', 0):.4f}, "
                f"ce={residual_metrics.get('residual_ce', 0):.4f}, "
                f"anchor={residual_metrics.get('residual_anchor', 0):.4f}"
            )

        self._replace_attention_routing()
        if self.srt_router:
            s = self.srt_router.summary()
            component_info = (
                f", components={s['n_components']}"
                if "n_components" in s
                else ""
            )
            print(
                f"[{self.router_type.upper()}] Router: {s['n_tasks']} tasks, K={s['K']}, "
                f"shrinkage={s['shrinkage']}{component_info}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Embedding extraction
    # ─────────────────────────────────────────────────────────────────────────

    def _extract_task_embeddings(
        self, max_samples: Optional[int] = None
    ) -> Tuple[torch.Tensor, List]:
        """Extract (B, d) embeddings for current training task."""
        if max_samples is None:
            max_samples = self.srt_max_emb_samples

        # ── Mode 1: disk cache ────────────────────────────────────────────
        if self.srt_skip_forward:
            cur_task = self.task_order[self.cur_task_id]
            emb_path = self._srt_emb_cache_path(cur_task)
            if emb_path and os.path.exists(emb_path):
                print(f"  [SIGROUTE-SIGNATURE] ★ LOAD FROM CACHE: {emb_path}")
                data = np.load(emb_path, allow_pickle=True)
                embs = torch.from_numpy(data["embeddings"]).float()
                embs = embs[:max_samples]
                print(f"  [SIGROUTE-SIGNATURE]   → {embs.shape[0]} embeddings, dim={embs.shape[1]}")
                return embs, []
            print(f"  [SIGROUTE-SIGNATURE] Cache miss for '{cur_task}' → falling back to forward pass")

        # ── Mode 2: forward pass through frozen backbone ──────────────────
        core = self.model.model
        encoder_frozen = getattr(core, "encoder_frozen", None)
        if encoder_frozen is None:
            print("  [SIGROUTE-SIGNATURE] WARNING: encoder_frozen not attached. Returning empty embeddings.")
            return torch.empty(0), []

        n_samples = len(self.train_dataset)
        if max_samples is not None:
            n_samples = min(n_samples, max_samples * self.srt_batch_size)
        if n_samples == 0:
            return torch.empty(0), []

        prompts = [
            build_superni_source_prompt(self.train_dataset[idx])
            for idx in range(n_samples)
        ]

        try:
            device = next(encoder_frozen.parameters()).device
        except StopIteration:
            device = next(self.model.parameters()).device

        print(
            f"  [SIGROUTE-SIGNATURE] → Forward extraction ({n_samples} samples, "
            f"batch_size={self.srt_batch_size})"
        )
        route_max_length, route_add_special_tokens = resolve_srt_profile(
            self.srt_profile,
            self.max_source_length,
        )
        embs = extract_route_embeddings_from_texts(
            encoder_frozen=encoder_frozen,
            tokenizer=self.tokenizer,
            texts=prompts,
            batch_size=self.srt_batch_size,
            max_length=route_max_length,
            device=device,
            add_special_tokens=route_add_special_tokens,
        )
        if embs.shape[0] == 0:
            return torch.empty(0), []
        return torch.from_numpy(embs).float(), []

    def _srt_emb_cache_path(self, task_name: str) -> Optional[str]:
        model_name = getattr(self.model.config, "_name_or_path", None) or ""
        backbone = None
        if "llama-3" in model_name.lower():
            backbone = "Meta-Llama-3-8B"
        elif "llama-2" in model_name.lower() or "llama_2" in model_name.lower():
            backbone = "Llama-2-7b-hf"
        if backbone is None:
            return None
        split = "SuperNI" if task_name.startswith("task") else "Long_Sequence"
        root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
            "new_gainlora", "embeddings",
        )
        return os.path.join(root, backbone, split, task_name, "train.npz")

    # ─────────────────────────────────────────────────────────────────────────
    # Task-signature storage and routing
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_and_store_signature(self, task_id: str):
        """Extract embeddings + fit K-GMM components."""
        if self.srt_router is None:
            self._srt_init()
        h_train, _ = self._extract_task_embeddings(self.srt_max_emb_samples)
        if h_train.shape[0] == 0:
            print(f"  [SIGROUTE-SIGNATURE] WARNING: no embeddings for task '{task_id}', skipping signature.")
            return

        sig = self.srt_router.add_task(
            task_id=task_id,
            h_train=h_train.float().cpu().numpy(),
        )
        print(
            f"  [{self.router_type.upper()}] Task '{task_id}': K={len(sig.components)} components, "
            f"n={sig.n_total}, shrinkage={sig.shrinkage}"
        )

    def _replace_attention_routing(self):
        """Wire the fitted router into LlamaModel."""
        if self.srt_router is None or len(self.srt_router.signatures) == 0:
            return

        core = self.model.model
        current_task = self.task_order[self.cur_task_id]

        # slot 0 = current; slot k = task_order[cur_task_id - k]  (reverse chron)
        task_id_to_idx: Dict[str, int] = {current_task: 0}
        for prev_idx in range(self.cur_task_id):
            task_id_to_idx[self.task_order[prev_idx]] = self.cur_task_id - prev_idx

        core.srt_router = self.srt_router
        core.srt_task_id_to_idx = task_id_to_idx
        core.use_srt_routing = True

        # Attach router device
        try:
            device = next(self.model.parameters()).device
            self.srt_router.to(device)
        except Exception:
            pass

        print(
            f"  [{self.router_type.upper()}] Wired router: {len(self.srt_router.signatures)} experts, "
            f"cur={current_task}, mapping={task_id_to_idx}"
        )

    def save_srt_signatures(self, output_dir: str):
        """Save router state."""
        if self.srt_router is None:
            return
        path = os.path.join(output_dir, "sepia_router")
        self.srt_router.save(path)
        print(f"  [{self.router_type.upper()}] Saved router → {path}")

    def load_srt_signatures(self, checkpoint_dir: str, wire_model: bool = False):
        """Load router state."""
        path = os.path.join(checkpoint_dir, "sepia_router")
        if not os.path.exists(path):
            # Try legacy srt_signatures.npz
            legacy = os.path.join(checkpoint_dir, "srt_signatures.npz")
            if os.path.exists(legacy):
                print(f"  [{self.router_type.upper()}] No sepia_router/ found; skipping legacy signature file.")
            else:
                print(f"  [{self.router_type.upper()}] No signatures found at {path}")
            return

        # Get embedding dim from model
        try:
            d = self.model.config.hidden_size
        except Exception:
            d = 4096

        # Re-create router with correct embedding dim before loading
        if self.router_type == "tbdpen":
            self.srt_router = TBDPENRouter(
                d=d,
                K=self.srt_K_components,
                shrinkage=self.srt_shrinkage,
                til_degradation=self.til_degradation,
                topology_k=self.topology_k,
                boundary_thresh=self.boundary_thresh,
                boundary_condition_max=self.boundary_condition_max,
                residual_hidden=self.energy_hidden,
                residual_lr=self.residual_lr,
                residual_epochs=self.residual_epochs,
                eta_boundary=self.eta_boundary,
                n_confident=self.n_confident,
                n_boundary=self.n_boundary,
                partition_seed=self.router_seed,
                router_mode=self.router_mode,
                copula_rank=self.copula_rank,
            )
        else:
            self.srt_router = SEPIARouter(
                d=d,
                K=self.srt_K_components,
                shrinkage=self.srt_shrinkage,
                residual_lr=self.residual_lr,
                residual_epochs=self.residual_epochs,
                lambda_anchor=self.lambda_anchor,
                eta_boundary=self.eta_boundary,
                n_confident=self.n_confident,
                n_boundary=self.n_boundary,
                boundary_thresh=self.boundary_thresh,
                partition_seed=self.router_seed,
            )

        self.srt_router.load(path)
        print(f"  [{self.router_type.upper()}] Loaded {len(self.srt_router.signatures)} experts from {path}")

        if wire_model and len(self.srt_router.signatures) > 0:
            self._replace_attention_routing()

    # ─────────────────────────────────────────────────────────────────────────
    # Legacy warm-init: anchor-weighted softmax over past tasks
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_sgwi_weights(self) -> Dict[str, float]:
        """
        Softmax weights over past experts based on the router's anchor posteriors.

        Uses Mahalanobis distance from current task centroid to each past centroid,
        weighted by anchor posterior probability.
        """
        if self.srt_router is None or len(self.srt_router.signatures) == 0:
            return {}

        h_train, _ = self._extract_task_embeddings(self.srt_max_emb_samples)
        if h_train.shape[0] == 0:
            return {}

        current_mu = h_train.mean(dim=0).cpu().numpy()
        weights_raw: Dict[str, float] = {}

        # Use the router's anchor posteriors for distance computation
        H_t = torch.from_numpy(current_mu.reshape(1, -1).astype(np.float32))
        try:
            device = next(self.model.parameters()).device
            H_t = H_t.to(device)
        except Exception:
            pass

        # Get anchor logits.  Legacy warm-init only reads the posterior, so scoring
        # runs under no_grad: the energy head is a live nn.Module, and even when
        # residual_scale == 0 (score / copula modes) the product keeps the graph
        # attached, which makes the tensor non-convertible to numpy.  Detaching
        # changes no value.
        with torch.no_grad():
            anchor_logits, posteriors, _ = self.srt_router._anchor_logits(H_t)
        posteriors_np = posteriors.detach().float().cpu().numpy()[0]

        # Use anchor posterior directly as similarity weights.  The previous
        # implementation treated posterior probabilities as distances and then
        # applied exp(-p/tau), which inverted the intended preference.
        for e_idx, eid in enumerate(self.srt_router.task_ids):
            mix = self.srt_router.signatures[eid]
            if not mix.components:
                continue
            weights_raw[eid] = max(float(posteriors_np[e_idx]), 0.0)

        if not weights_raw:
            return {}
        if len(weights_raw) == 1:
            return {k: 1.0 for k in weights_raw}

        Z = sum(weights_raw.values()) + 1e-12
        return {k: w / Z for k, w in weights_raw.items()}

    # ─────────────────────────────────────────────────────────────────────────
    # Legacy warm-init: lora_A via SVD
    # ─────────────────────────────────────────────────────────────────────────

    def _sgwi_init_a(self, srt_weights: Dict[str, float]):
        """
        ΔW = Σ_s w_s · (B_s @ A_s)
        SVD(ΔW): U, S, Vt
        A_new = sqrt(S[:r]) * Vt[:r, :]
        """
        model = self.model
        device = next(model.parameters()).device

        fused, skipped = 0, 0
        for name, module in model.named_modules():
            if not (hasattr(module, "lora_q") and hasattr(module, "lora_v")):
                continue
            prev_q = getattr(module, "previous_lora_weights_q", None)
            prev_v = getattr(module, "previous_lora_weights_v", None)
            if not prev_q:
                continue

            for lora_cur, prev_list in [
                (module.lora_q, prev_q),
                (module.lora_v, prev_v),
            ]:
                if prev_list is None:
                    continue

                delta_W = self._weighted_delta_w(srt_weights, prev_list)
                if delta_W is None:
                    skipped += 1
                    continue

                try:
                    U, S, Vt = torch.linalg.svd(
                        delta_W.to(device), full_matrices=False
                    )
                    # The rank must come from the tensor being written.  Reading
                    # it from self.args returned the default 8 on every run,
                    # because HF TrainingArguments carries no lora_r field, so
                    # this warm-init raised a shape error and was silently
                    # skipped whenever the LoRA rank was not 8 (all of SuperNI,
                    # which uses r=4 to match the GainLoRA baseline).
                    r = min(lora_cur.lora_A.shape[0], S.numel())
                    A_new = torch.sqrt(S[:r] + 1e-12).unsqueeze(1) * Vt[:r, :]
                    lora_cur.lora_A.data[:r].copy_(A_new.to(lora_cur.lora_A.device))
                    fused += 1
                except Exception as exc:
                    print(f"[SIGROUTE-WARMINIT-A] SVD failed for {name}: {exc}")
                    skipped += 1

        print(f"[SIGROUTE-WARMINIT-A] Warm-init A done: {fused} modules, {skipped} skipped")

    # ─────────────────────────────────────────────────────────────────────────
    # Legacy warm-init: lora_B via least-squares
    # ─────────────────────────────────────────────────────────────────────────

    def _fuse_past_lora_adapters(self, srt_weights: Dict[str, float]):
        """
        B_warm = ΔW @ A_cur^T @ (A_cur @ A_cur^T + εI)^{-1}
        """
        model = self.model
        device = next(model.parameters()).device

        fused, skipped = 0, 0
        for name, module in model.named_modules():
            if not (hasattr(module, "lora_q") and hasattr(module, "lora_v")):
                continue
            prev_q = getattr(module, "previous_lora_weights_q", None)
            prev_v = getattr(module, "previous_lora_weights_v", None)
            if not prev_q:
                continue

            for lora_cur, prev_list in [
                (module.lora_q, prev_q),
                (module.lora_v, prev_v),
            ]:
                if prev_list is None:
                    continue

                delta_W = self._weighted_delta_w(srt_weights, prev_list)
                if delta_W is None:
                    skipped += 1
                    continue

                try:
                    A_cur = lora_cur.lora_A.data.float().to(device)
                    AtA = A_cur @ A_cur.T
                    eps = 1e-4 * torch.eye(A_cur.shape[0], device=device)
                    B_warm = (
                        delta_W.to(device)
                        @ A_cur.T
                        @ torch.linalg.inv(AtA + eps)
                    )
                    lora_cur.lora_B.data.copy_(B_warm.to(lora_cur.lora_B.device))
                    fused += 1
                except Exception as exc:
                    print(f"[SIGROUTE-WARMINIT-B] lora_B warm-init failed for {name}: {exc}")
                    skipped += 1

        print(f"[SIGROUTE-WARMINIT-B] Warm-init B done: {fused} modules, {skipped} skipped")

    # ─────────────────────────────────────────────────────────────────────────
    # Shared helper: weighted ΔW
    # ─────────────────────────────────────────────────────────────────────────

    def _weighted_delta_w(
        self,
        srt_weights: Dict[str, float],
        prev_list: nn.ModuleList,
    ) -> Optional[torch.Tensor]:
        """Compute ΔW = Σ_s w_s * (B_s @ A_s)."""
        delta_W = None
        for task_id, w_s in srt_weights.items():
            if isinstance(task_id, str):
                try:
                    pos = self.task_order.index(task_id)
                    idx = (self.cur_task_id - 1) - pos
                except ValueError:
                    continue
            else:
                idx = int(task_id)

            if idx < 0 or idx >= len(prev_list):
                continue

            pl = prev_list[idx]
            BA = pl.lora_B.data.float() @ pl.lora_A.data.float()
            delta_W = w_s * BA if delta_W is None else delta_W + w_s * BA

        if delta_W is None or delta_W.norm().item() < 1e-10:
            return None
        return delta_W
