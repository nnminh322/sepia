"""
T5 SEPIA orchestration (old_idea.md) — one continual round, self-contained.

Per round (task = ``basename(task_config_dir)``):
  1. build stock T5 + frozen backbone + multi-expert LoRA (q/v); load the ``cur_task_id``
     previous experts (frozen) from ``--previous_lora_path``; append the current expert.
  2. fit the current task signature, then train the current expert with the
     geometry-guided seq2seq loss (Contribution 2);
  3. ``on_task_end``: keep that signature fixed and train the energy residual
     (Contribution 1); save the current expert (``lora_weights_A/B.pt``) + router state;
  4. **continual eval** — for every SEEN task ``j ≤ cur`` predict its test split with the
     T-BDPEN router (per-sample one-hot expert selection) and write
     ``all_results.json`` with ``predict_eval_rougeL_for_<task>`` /
     ``predict_exact_match_for_<task>`` keys (consumed by ``score.py``).

The shell drives the rounds; ``score.py`` aggregates the continual matrix at the end.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, replace
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, HfArgumentParser, Seq2SeqTrainingArguments, set_seed

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root -> `import src.…`

import src.sigroute.backbone.t5 as backbone
import src.sigroute.expert.bank as expert_bank
from src.sigroute.data.cl_datasets import ListDataset, Seq2SeqCollator, load_cl_dataset
from src.sigroute.trainer.seq2seq import T5SepiaTrainer
from src.sigroute.evaluation.metrics_text import compute_metrics, compute_grouped_metrics  # shared with LLaMA (no new deps)
from src.sigroute.evaluation.prediction_cache import (
    build_manifest as build_prediction_cache_manifest,
    checkpoint_identity,
    examples_identity,
    manifests_match,
    router_checkpoint_identity,
    value_identity,
)


def _decode_predictions(predictions_ids, tokenizer, ignore_idx: int = -100):
    """Decode generated token ids → strings (T5: no instruction prefix to strip)."""
    if hasattr(predictions_ids, "cpu"):
        predictions_ids = predictions_ids.cpu().numpy()
    arr = np.asarray(predictions_ids)
    arr = np.where((arr == ignore_idx) | (arr < 0), tokenizer.pad_token_id, arr)
    return [d.strip() for d in tokenizer.batch_decode(arr, skip_special_tokens=True)]


def _build_compute_metrics(tokenizer):
    """Seq2SeqTrainer metric callback for in-training dev eval (shared baseline_metrics)."""
    def _cm(eval_pred):
        preds = eval_pred.predictions
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = _decode_predictions(preds, tokenizer)
        decoded_labels = _decode_predictions(eval_pred.label_ids, tokenizer)
        return compute_metrics(decoded_preds, decoded_labels)
    return _cm


def _load_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except Exception as exc:
        raise RuntimeError(f"Cannot read strict provenance manifest {path}: {exc}") from exc


def _validate_offline_router_manifest(
    *,
    router_source: str,
    router_variant: str,
    task_prefix: List[str],
    seed: int,
) -> None:
    """Validate a router built causally from frozen embeddings, including Full."""

    manifest_path = os.path.join(router_source, "ablation_router_manifest.json")
    if not os.path.isfile(manifest_path):
        raise RuntimeError(f"Strict router-ablation provenance is missing: {manifest_path}")
    manifest = _load_json(manifest_path)
    if manifest.get("task_prefix") != task_prefix:
        raise RuntimeError(f"Strict router-ablation prefix mismatch: {manifest_path}")
    from src.sigroute.ablation.config import ROUTER_PRESETS

    expected_router = asdict(ROUTER_PRESETS[router_variant])
    if manifest.get("router") != expected_router:
        raise RuntimeError(
            f"Strict router-ablation preset mismatch in {manifest_path}: "
            f"expected {expected_router!r}, found {manifest.get('router')!r}"
        )
    expected_protocol = {
        "protocol": "t5_ablation_router_v4",
        "seed": seed,
        "signature_max_samples": 0,
        "residual_max_samples": 500,
        "dr_enabled": False,
    }
    for key, value in expected_protocol.items():
        if manifest.get(key) != value:
            raise RuntimeError(
                f"Strict router-ablation protocol mismatch in {manifest_path}: "
                f"{key}={manifest.get(key)!r}, expected {value!r}"
            )
    if manifest.get("artifact_identity") != router_checkpoint_identity(router_source):
        raise RuntimeError(f"Strict router-ablation checkpoint changed after build: {router_source}")
    bootstrap_path = manifest.get("bootstrap_path")
    bootstrap_identity = manifest.get("bootstrap_identity")
    if bootstrap_path:
        if not bootstrap_identity:
            raise RuntimeError(f"Strict router bootstrap identity is missing: {manifest_path}")
        # Distributed workers may gather the branch without preserving the
        # builder's absolute bootstrap path.  When it is still reachable,
        # verify it byte-for-byte; otherwise the recorded identity remains a
        # sealed part of the branch manifest/config hash.
        if os.path.isdir(bootstrap_path) and bootstrap_identity != router_checkpoint_identity(bootstrap_path):
            raise RuntimeError(f"Strict router bootstrap changed after build: {bootstrap_path}")


def _validate_strict_ablation_sources(
    *,
    ablation_name: str,
    model_args,
    task_order: List[str],
    cur_task_id: int,
    expert_sources: List[str],
    seed: int,
) -> List[dict]:
    """Bind a row label to the intended expert/router banks on first evaluation."""

    from src.sigroute.ablation.config import (
        ABLATION_ROWS,
        EXPERT_LADDER_ROWS,
        ROUTER_CONTROL_ROWS,
        ablation_row,
    )

    if ablation_name == "full":
        expert_variant = router_variant = "full"
    elif (
        ablation_name in ABLATION_ROWS
        or ablation_name in ROUTER_CONTROL_ROWS
        or ablation_name in EXPERT_LADDER_ROWS
    ):
        row = ablation_row(ablation_name)
        expert_variant, router_variant = row.expert_variant, row.router_variant
    else:
        raise RuntimeError(f"Unknown strict ablation label {ablation_name!r}")

    allow_legacy_full = os.environ.get("T5_ABLATION_ALLOW_LEGACY_FULL", "0") == "1"
    expected_expert_label = f"expert_{expert_variant}"
    expert_checkpoint_ids: List[dict] = []
    for idx, source in enumerate(expert_sources):
        source_identity = checkpoint_identity(source)
        expert_checkpoint_ids.append(source_identity)
        manifest_path = os.path.join(source, "ablation_manifest.json")
        if not os.path.isfile(manifest_path):
            if expert_variant == "full" and allow_legacy_full:
                print(f"[T5-SIGROUTE] WARNING: manually allowed legacy Full expert: {source}")
                continue
            raise RuntimeError(f"Strict expert provenance is missing: {manifest_path}")
        manifest = _load_json(manifest_path)
        expected = {
            "ablation": expected_expert_label,
            "mode": "train",
            "model": model_args.model_name_or_path,
            "lora_r": model_args.lora_r,
            "lora_alpha": model_args.lora_alpha,
            "lora_dropout": model_args.lora_dropout,
            "seed": seed,
            "task": task_order[idx],
            "task_prefix": task_order[: idx + 1],
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise RuntimeError(
                    f"Strict expert provenance mismatch in {manifest_path}: "
                    f"{key}={manifest.get(key)!r}, expected {value!r}"
                )
        if manifest.get("artifact_identity", {}).get("expert") != source_identity:
            raise RuntimeError(f"Strict expert checkpoint changed after training: {source}")

    router_source = model_args.srt_load_path
    if router_variant == "full":
        manifest_path = os.path.join(router_source, "ablation_manifest.json")
        if not os.path.isfile(manifest_path):
            offline_manifest = os.path.join(router_source, "ablation_router_manifest.json")
            if os.path.isfile(offline_manifest):
                _validate_offline_router_manifest(
                    router_source=router_source,
                    router_variant="full",
                    task_prefix=task_order[: cur_task_id + 1],
                    seed=seed,
                )
            elif allow_legacy_full:
                print(f"[T5-SIGROUTE] WARNING: manually allowed legacy Full router: {router_source}")
                return expert_checkpoint_ids
            else:
                raise RuntimeError(f"Strict Full-router provenance is missing: {manifest_path}")
        else:
            manifest = _load_json(manifest_path)
            expected = {
                "ablation": "expert_full",
                "mode": "train",
                "model": model_args.model_name_or_path,
                "lora_r": model_args.lora_r,
                "lora_alpha": model_args.lora_alpha,
                "lora_dropout": model_args.lora_dropout,
                "seed": seed,
                "task": task_order[cur_task_id],
                "task_prefix": task_order[: cur_task_id + 1],
            }
            for key, value in expected.items():
                if manifest.get(key) != value:
                    raise RuntimeError(
                        f"Strict Full-router provenance mismatch in {manifest_path}: "
                        f"{key}={manifest.get(key)!r}, expected {value!r}"
                    )
            if manifest.get("artifact_identity", {}).get("router") != router_checkpoint_identity(router_source):
                raise RuntimeError(f"Strict Full router changed after training: {router_source}")
    else:
        _validate_offline_router_manifest(
            router_source=router_source,
            router_variant=router_variant,
            task_prefix=task_order[: cur_task_id + 1],
            seed=seed,
        )
    return expert_checkpoint_ids


# ─────────────────────────────────────────────────────────────────────────────
# Arguments
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": "T5 model path or HF id"})
    lora_r: int = field(default=4)
    lora_alpha: float = field(default=32)
    lora_dropout: float = field(default=0.0)
    previous_lora_path: Optional[str] = field(
        default=None, metadata={"help": "comma-separated previous saved_weights dirs (chronological)"}
    )
    srt_load_path: Optional[str] = field(
        default=None, metadata={"help": "previous round's saved_weights dir to load router state from"}
    )
    current_lora_path: Optional[str] = field(
        default=None,
        metadata={"help": "eval-only (no --do_train): this round's saved_weights dir; load the current "
                          "task's already-trained expert from it instead of training a fresh one."},
    )
    strict_eval_sources: bool = field(
        default=False,
        metadata={"help": "hard-fail on crossed expert/router provenance mismatches during eval"},
    )
    ablation_name: Optional[str] = field(
        default=None, metadata={"help": "optional provenance label; does not alter model behavior"}
    )


@dataclass
class DataArguments:
    data_dir: str = field(default=None)
    task_order: str = field(default=None, metadata={"help": "comma-separated full task order"})
    task_config_dir: str = field(default=None, metadata={"help": "current task's config dir (basename = task)"})
    max_source_length: int = field(default=512)
    max_target_length: int = field(default=128)
    max_num_instances_per_task: int = field(default=0, metadata={"help": "0 = all"})
    srt_max_emb_samples: int = field(default=500)
    prediction_cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "optional expert-bank-specific generation cache used by crossed eval"},
    )
    # Accepted-and-ignored (shell compatibility / cosmetic):
    add_task_name: bool = field(default=False)
    add_dataset_name: bool = field(default=False)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction with router routing
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _expert_preds_on_task(model, tokenizer, collator, examples, task_name, expert_idx,
                          n_experts, gen_max_len, eval_bsz, device, cache_dir,
                          strict_cache_context=None):
    """Expert ``expert_idx``'s generations on one task's test set — cached on disk.

    A frozen expert + frozen backbone + greedy decoding ⇒ the output for a given sample is
    deterministic and never changes across rounds. So generate each ``(expert, task)`` ONCE
    and reuse the cached ``jsonl`` (this is what makes continual eval cheap — like the LLaMA
    smart pipeline's prediction reuse).
    """
    cache_file = os.path.join(cache_dir, task_name, f"expert_{expert_idx}.jsonl")
    cache_manifest_file = os.path.join(cache_dir, task_name, f"expert_{expert_idx}.manifest.json")
    expected_manifest = None
    if strict_cache_context is not None:
        expert_sources = strict_cache_context["expert_sources"]
        expert_checkpoints = strict_cache_context["expert_checkpoints"]
        if expert_idx >= len(expert_sources) or expert_idx >= len(expert_checkpoints):
            raise RuntimeError(
                f"Strict cache has no checkpoint identity for expert {expert_idx}; "
                f"available={len(expert_checkpoints)}"
            )
        expected_manifest = build_prediction_cache_manifest(
            task_name=task_name,
            expert_idx=expert_idx,
            expert_checkpoint=expert_checkpoints[expert_idx],
            examples=examples_identity(examples),
            model=strict_cache_context["model"],
            generation=strict_cache_context["generation"],
            expert_source=expert_sources[expert_idx],
        )
    if os.path.exists(cache_file):
        lines = open(cache_file, encoding="utf-8").read().splitlines()
        cache_is_valid = len(lines) == len(examples)
        if cache_is_valid and expected_manifest is not None:
            try:
                with open(cache_manifest_file, encoding="utf-8") as stream:
                    existing_manifest = json.load(stream)
                cache_is_valid = manifests_match(existing_manifest, expected_manifest)
            except (OSError, ValueError, TypeError):
                cache_is_valid = False
            if not cache_is_valid:
                print(
                    f"[T5-SIGROUTE] strict cache invalidated: task={task_name} "
                    f"expert={expert_idx} path={cache_file}"
                )
        if cache_is_valid:
            return [json.loads(l)["prediction"] for l in lines]

    model.eval()
    loader = DataLoader(ListDataset(examples), batch_size=eval_bsz, collate_fn=collator)
    preds: List[str] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        bsz = input_ids.shape[0]
        expert_bank.set_routing_weights(model, expert_bank.one_hot_routing([expert_idx] * bsz, n_experts, device))
        gen = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                             max_new_tokens=gen_max_len, num_beams=1)
        preds.extend(_decode_predictions(gen, tokenizer))
    expert_bank.set_routing_weights(model, None)

    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    if expected_manifest is None:
        # Preserve the exact legacy behavior when strict source validation is off.
        with open(cache_file, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps({"prediction": p}, ensure_ascii=False) + "\n")
    else:
        cache_tmp = f"{cache_file}.tmp.{os.getpid()}"
        manifest_tmp = f"{cache_manifest_file}.tmp.{os.getpid()}"
        with open(cache_tmp, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps({"prediction": p}, ensure_ascii=False) + "\n")
        with open(manifest_tmp, "w", encoding="utf-8") as f:
            json.dump(expected_manifest, f, indent=2, ensure_ascii=False)
        os.replace(cache_tmp, cache_file)
        os.replace(manifest_tmp, cache_manifest_file)
    return preds


@torch.no_grad()
def predict_task_cached(model, tokenizer, collator, examples, task_name, gen_max_len, eval_bsz,
                        router, task_order, n_experts, device, cache_dir,
                        strict_routes: bool = False, strict_cache_context=None):
    """Route each sample (cheap: frozen encoder + router), then assemble predictions from
    per-expert CACHED generations — re-generating only an ``(expert, task)`` not produced in a
    prior round. Identical result to per-sample online routing; much cheaper across rounds."""
    model.eval()
    cur_idx = n_experts - 1
    loader = DataLoader(ListDataset(examples), batch_size=eval_bsz, collate_fn=collator)
    idxs: List[int] = []
    for batch in loader:
        h = backbone.frozen_embed(model, batch["input_ids"].to(device),
                                  batch["attention_mask"].to(device)).cpu().numpy()
        route_ids, _ = router.route(h)
        for route_id in route_ids:
            route_name = str(route_id)
            if route_name not in task_order:
                if strict_routes:
                    raise RuntimeError(
                        f"Router selected unknown task {route_name!r}; known task order is {task_order}"
                    )
                idxs.append(cur_idx)
            else:
                idxs.append(task_order.index(route_name))

    # only the experts actually selected need predictions on this task (cached + reused)
    expert_preds = {
        e: _expert_preds_on_task(model, tokenizer, collator, examples, task_name, e,
                                 n_experts, gen_max_len, eval_bsz, device, cache_dir,
                                 strict_cache_context=strict_cache_context)
        for e in sorted(set(idxs))
    }
    return [expert_preds[idxs[s]][s] for s in range(len(examples))]


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = HfArgumentParser((ModelArguments, DataArguments, Seq2SeqTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    set_seed(training_args.seed)
    training_args.remove_unused_columns = False  # dataset is list-of-dicts

    task_order = [t.strip() for t in data_args.task_order.split(",") if t.strip()]
    cur_task = os.path.basename(os.path.normpath(data_args.task_config_dir))
    cur_task_id = task_order.index(cur_task)
    seen_tasks = task_order[: cur_task_id + 1]
    n_experts = cur_task_id + 1
    print(f"[T5-SIGROUTE] round {cur_task_id + 1}/{len(task_order)}: task='{cur_task}' "
          f"seen={seen_tasks}")

    # ── tokenizer + model (frozen backbone + LoRA experts) ─────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer.model_max_length = int(1e9)  # we truncate explicitly; silence length warnings
    dtype = torch.bfloat16 if training_args.bf16 else (torch.float16 if training_args.fp16 else None)
    model, _ = backbone.build_sepia_t5(
        model_args.model_name_or_path,
        lora_r=model_args.lora_r, lora_alpha=model_args.lora_alpha, lora_dropout=model_args.lora_dropout,
        cur_task_id=cur_task_id, torch_dtype=dtype, attach_encoder=True,
    )
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None  # drop flan-t5's default max_length=20 → silence the
        # "max_new_tokens vs max_length" warning (we always pass max_new_tokens explicitly; behavior unchanged)
    # previous experts (frozen), chronological order
    prev_dirs = [p for p in (model_args.previous_lora_path or "").split(",") if p.strip()]
    for d in prev_dirs:
        a = torch.load(os.path.join(d, "lora_weights_A.pt"), map_location="cpu", weights_only=True)
        b = torch.load(os.path.join(d, "lora_weights_B.pt"), map_location="cpu", weights_only=True)
        expert_bank.load_previous_expert(model, a, b)
    if len(prev_dirs) != cur_task_id:
        message = f"{len(prev_dirs)} previous experts loaded but cur_task_id={cur_task_id}"
        if model_args.strict_eval_sources:
            raise RuntimeError(f"[T5-SIGROUTE] strict eval source mismatch: {message}")
        print(f"[T5-SIGROUTE] WARNING: {message}")
    # current expert: TRAIN a fresh one (train phase) or LOAD this round's saved one (eval phase)
    if training_args.do_train:
        expert_bank.add_task_expert(model)               # current expert (index cur_task_id)
        n_trainable = expert_bank.set_current_trainable(model)
        print(f"[T5-SIGROUTE] experts={n_experts}, trainable LoRA params={n_trainable}")
    else:
        cdir = model_args.current_lora_path
        if not cdir:
            raise ValueError("eval-only (no --do_train) needs --current_lora_path "
                             "(this round's saved_weights with the trained current expert)")
        a = torch.load(os.path.join(cdir, "lora_weights_A.pt"), map_location="cpu", weights_only=True)
        b = torch.load(os.path.join(cdir, "lora_weights_B.pt"), map_location="cpu", weights_only=True)
        expert_bank.load_previous_expert(model, a, b)    # append current expert (frozen) from disk — no training
        print(f"[T5-SIGROUTE] eval-only: experts={n_experts} (current loaded from {cdir})")

    # ── collator (+ train/dev datasets only when training) ──────────────────
    collator = Seq2SeqCollator(
        tokenizer=tokenizer, model=model,
        max_source_length=data_args.max_source_length,
        max_target_length=data_args.max_target_length,
        pad_to_multiple_of=8 if dtype is not None else None,
    )
    if training_args.do_train:
        train_examples = load_cl_dataset(
            data_args.data_dir, data_args.task_config_dir, "train",
            max_num_instances=data_args.max_num_instances_per_task or None,
        )
        dev_examples = load_cl_dataset(
            data_args.data_dir, data_args.task_config_dir, "dev", max_num_instances=None,
        )
        print(f"[T5-SIGROUTE] train examples: {len(train_examples)}, dev examples: {len(dev_examples)}")
        train_ds, eval_ds = ListDataset(train_examples), ListDataset(dev_examples)
        compute_metrics_fn = _build_compute_metrics(tokenizer)
    else:
        train_ds = eval_ds = compute_metrics_fn = None  # eval-only: no training datasets needed

    # ── trainer (training: dev eval picks best expert; eval-only: only LOADS router_i) ──
    trainer = T5SepiaTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics_fn,
        task_order=task_order,
        cur_task_id=cur_task_id,
        srt_load_path=model_args.srt_load_path,
        srt_max_emb_samples=data_args.srt_max_emb_samples,
        strict_router_load=bool(model_args.strict_eval_sources or model_args.ablation_name),
    )

    strict_expert_checkpoint_ids = None
    if model_args.strict_eval_sources and training_args.do_predict:
        loaded_router_tasks = [str(task) for task in trainer.router.signatures.keys()]
        if loaded_router_tasks != seen_tasks:
            raise RuntimeError(
                "[T5-SIGROUTE] strict router prefix mismatch: "
                f"expected {seen_tasks}, loaded {loaded_router_tasks} from {model_args.srt_load_path}"
            )
        if model_args.ablation_name:
            from src.sigroute.ablation.config import (
                ABLATION_ROWS,
                EXPERT_LADDER_ROWS,
                ROUTER_CONTROL_ROWS,
                ROUTER_PRESETS,
                ablation_row,
            )

            if model_args.ablation_name == "full":
                # ROUTER_PRESETS["full"] is the E3a/E3b ablation anchor (used by
                # gaussian_score/no_topology_witness to isolate one axis of the
                # deprecated learned-residual router family) — it intentionally
                # keeps router_mode="full" and must not change. The router that
                # is actually trained and saved for the plain "full" row uses
                # TBDPEN_T5_ROUTER_MODE (the same env var T5SepiaTrainer reads,
                # default "copula"), so derive the expected router_mode from the
                # live environment rather than hardcoding it a second time.
                expected_router = replace(
                    ROUTER_PRESETS["full"],
                    router_mode=os.environ.get("TBDPEN_T5_ROUTER_MODE", "copula"),
                )
            elif (
                model_args.ablation_name in ABLATION_ROWS
                or model_args.ablation_name in ROUTER_CONTROL_ROWS
                or model_args.ablation_name in EXPERT_LADDER_ROWS
            ):
                expected_router = ROUTER_PRESETS[
                    ablation_row(model_args.ablation_name).router_variant
                ]
            else:
                raise RuntimeError(
                    f"[T5-SIGROUTE] unknown strict ablation label {model_args.ablation_name!r}"
                )
            actual_router = {
                "K": trainer.router.K,
                "shrinkage": trainer.router.shrinkage,
                "score_dist": trainer.router.score_dist,
                "router_mode": trainer.router.router_mode,
                "partition_mode": trainer.router.partition_mode,
                "partition_seed": trainer.router.partition_seed,
                "tilt_objective": trainer.router.tilt_objective,
            }
            expected_router_values = {
                "K": expected_router.K,
                "shrinkage": expected_router.shrinkage,
                "score_dist": expected_router.score_dist,
                "router_mode": expected_router.router_mode,
                "partition_mode": expected_router.partition_mode,
                "partition_seed": expected_router.partition_seed,
                "tilt_objective": expected_router.tilt_objective,
            }
            if actual_router != expected_router_values:
                raise RuntimeError(
                    "[T5-SIGROUTE] strict router preset mismatch: "
                    f"expected {expected_router_values}, loaded {actual_router}"
                )
            strict_expert_checkpoint_ids = _validate_strict_ablation_sources(
                ablation_name=model_args.ablation_name,
                model_args=model_args,
                task_order=task_order,
                cur_task_id=cur_task_id,
                expert_sources=[*prev_dirs, model_args.current_lora_path],
                seed=training_args.seed,
            )

    saved_dir = os.path.join(training_args.output_dir, "saved_weights")

    # ── train + fit router + save ──────────────────────────────────────────
    if training_args.do_train:
        trainer.train()
        trainer.restore_best_expert()  # load best-dev expert snapshot (if any) before saving
        trainer.on_task_end()
        os.makedirs(saved_dir, exist_ok=True)
        a_dict, b_dict = expert_bank.save_current_expert(model)
        torch.save(a_dict, os.path.join(saved_dir, "lora_weights_A.pt"))
        torch.save(b_dict, os.path.join(saved_dir, "lora_weights_B.pt"))
        trainer.save_router(saved_dir)
        if model_args.ablation_name:
            manifest = {
                "ablation": model_args.ablation_name,
                "mode": "train",
                "model": model_args.model_name_or_path,
                "lora_r": model_args.lora_r,
                "lora_alpha": model_args.lora_alpha,
                "lora_dropout": model_args.lora_dropout,
                "seed": training_args.seed,
                "task": cur_task,
                "task_prefix": seen_tasks,
                "srt_max_emb_samples": data_args.srt_max_emb_samples,
                "router_source_path": model_args.srt_load_path,
                "router_source_identity": (
                    router_checkpoint_identity(model_args.srt_load_path)
                    if model_args.srt_load_path else None
                ),
                "artifact_identity": {
                    "expert": checkpoint_identity(saved_dir),
                    "router": router_checkpoint_identity(saved_dir),
                },
                "training_protocol": {
                    "per_device_train_batch_size": training_args.per_device_train_batch_size,
                    "per_device_eval_batch_size": training_args.per_device_eval_batch_size,
                    "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                    "learning_rate": training_args.learning_rate,
                    "num_train_epochs": training_args.num_train_epochs,
                    "lr_scheduler_type": getattr(
                        training_args.lr_scheduler_type,
                        "value",
                        str(training_args.lr_scheduler_type),
                    ),
                    "warmup_steps": training_args.warmup_steps,
                    "max_source_length": data_args.max_source_length,
                    "max_target_length": data_args.max_target_length,
                    "generation_max_length": training_args.generation_max_length,
                    "bf16": bool(training_args.bf16),
                    "fp16": bool(training_args.fp16),
                    "gradient_checkpointing": bool(training_args.gradient_checkpointing),
                },
                "tbdpen_t5_env": {
                    key: value for key, value in sorted(os.environ.items())
                    if key.startswith("TBDPEN_T5_")
                },
            }
            with open(os.path.join(saved_dir, "ablation_manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)
        open(os.path.join(saved_dir, ".train_done"), "w").close()  # completion marker for smart-skip resume
        print(f"[T5-SIGROUTE] saved expert + router → {saved_dir}")

    # ── continual eval: predict the FULL seen-task test set ONCE, route each
    #    sample, then GROUP by task → true per-task scores (matches the original).
    #    NOTE: data_args.task_config_dir (the current task's config) already lists
    #    ALL seen tasks cumulatively, so this is the seen-set test in one pass.
    if training_args.do_predict:
        device = next(model.parameters()).device
        gen_max_len = training_args.generation_max_length or data_args.max_target_length
        eval_bsz = training_args.per_device_eval_batch_size

        strict_cache_context = None
        if model_args.strict_eval_sources:
            expert_sources = [*prev_dirs, model_args.current_lora_path]
            if len(expert_sources) != n_experts or any(not source for source in expert_sources):
                raise RuntimeError(
                    "[T5-SIGROUTE] strict cache source mismatch: "
                    f"expected {n_experts} expert paths, got {expert_sources}"
                )
            strict_cache_context = {
                "expert_sources": expert_sources,
                "expert_checkpoints": (
                    strict_expert_checkpoint_ids
                    if strict_expert_checkpoint_ids is not None
                    else [checkpoint_identity(source) for source in expert_sources]
                ),
                "model": {
                    "model_name_or_path": model_args.model_name_or_path,
                    "model_config": value_identity(model.config.to_dict()),
                    "model_commit": getattr(model.config, "_commit_hash", None),
                    "tokenizer": {
                        "class": type(tokenizer).__name__,
                        "name_or_path": getattr(tokenizer, "name_or_path", None),
                        "vocab_size": len(tokenizer),
                        "special_tokens": {
                            key: str(value)
                            for key, value in tokenizer.special_tokens_map.items()
                        },
                        "commit": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
                    },
                    "lora_r": model_args.lora_r,
                    "lora_alpha": model_args.lora_alpha,
                    "lora_dropout": model_args.lora_dropout,
                    "dtype": str(next(model.parameters()).dtype),
                },
                "generation": {
                    "max_source_length": data_args.max_source_length,
                    "max_target_length": data_args.max_target_length,
                    "generation_max_length": gen_max_len,
                    "num_beams": 1,
                },
            }

        test_examples = load_cl_dataset(
            data_args.data_dir, data_args.task_config_dir, "test", max_num_instances=None,
        )
        # per-expert prediction cache, SHARED across rounds (frozen experts → outputs reusable)
        cache_dir = data_args.prediction_cache_dir or os.path.join(
            os.path.dirname(os.path.normpath(training_args.output_dir)), "pred_cache"
        )
        from collections import OrderedDict
        _by_task = OrderedDict()
        for ex in test_examples:                       # cumulative test is already task-grouped
            _by_task.setdefault(ex["Dataset"], []).append(ex)
        preds: List[str] = []
        for _task_name, _exs in _by_task.items():
            preds.extend(predict_task_cached(
                model, tokenizer, collator, _exs, _task_name, gen_max_len, eval_bsz,
                trainer.router, task_order, n_experts, device, cache_dir,
                strict_routes=model_args.strict_eval_sources,
                strict_cache_context=strict_cache_context,
            ))
        refs = [e["Instance"]["label"] for e in test_examples]
        groups = [e["Dataset"] for e in test_examples]
        grouped = compute_grouped_metrics(preds, refs, groups)  # {<metric>_for_<task>: v}

        all_results: dict = {}
        for task_j in seen_tasks:
            r = grouped.get(f"eval_rougeL_for_{task_j}", 0.0)
            em = grouped.get(f"exact_match_for_{task_j}", 0.0)
            all_results[f"predict_eval_rougeL_for_{task_j}"] = r
            all_results[f"predict_exact_match_for_{task_j}"] = em
            print(f"[T5-SIGROUTE] {task_j}: rougeL={r:.2f} em={em:.2f}")

        os.makedirs(training_args.output_dir, exist_ok=True)
        with open(os.path.join(training_args.output_dir, "predict_predictions.jsonl"), "w") as f:
            for ex, pr in zip(test_examples, preds):
                f.write(json.dumps({"Dataset": ex["Dataset"], "label": ex["Instance"]["label"],
                                    "prediction": pr}, ensure_ascii=False) + "\n")
        with open(os.path.join(training_args.output_dir, "all_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        if model_args.strict_eval_sources or model_args.ablation_name:
            eval_manifest = {
                "ablation": model_args.ablation_name,
                "mode": "cross_eval" if model_args.strict_eval_sources else "eval",
                "model": model_args.model_name_or_path,
                "lora_r": model_args.lora_r,
                "lora_alpha": model_args.lora_alpha,
                "lora_dropout": model_args.lora_dropout,
                "seed": training_args.seed,
                "task": cur_task,
                "task_prefix": seen_tasks,
                "previous_lora_paths": prev_dirs,
                "current_lora_path": model_args.current_lora_path,
                "router_path": model_args.srt_load_path,
                "prediction_cache_dir": cache_dir,
                "router_task_ids": [str(task) for task in trainer.router.signatures.keys()],
                "expert_checkpoint_ids": (
                    strict_cache_context["expert_checkpoints"]
                    if strict_cache_context is not None else None
                ),
                "router_checkpoint_id": (
                    router_checkpoint_identity(model_args.srt_load_path)
                    if model_args.srt_load_path else None
                ),
                "evaluation_protocol": {
                    "per_device_eval_batch_size": training_args.per_device_eval_batch_size,
                    "max_source_length": data_args.max_source_length,
                    "max_target_length": data_args.max_target_length,
                    "generation_max_length": gen_max_len,
                },
                "tbdpen_t5_env": {
                    key: value for key, value in sorted(os.environ.items())
                    if key.startswith("TBDPEN_T5_")
                },
            }
            with open(os.path.join(training_args.output_dir, "evaluation_sources.json"), "w", encoding="utf-8") as f:
                json.dump(eval_manifest, f, indent=2, ensure_ascii=False)
        # task_order.txt for score.py (written under outputs/ root)
        outputs_root = os.path.dirname(os.path.normpath(training_args.output_dir))
        with open(os.path.join(outputs_root, "task_order.txt"), "w") as f:
            f.write(",".join(task_order))
        open(os.path.join(training_args.output_dir, ".eval_done"), "w").close()  # marker for smart-skip resume
        print(f"[T5-SIGROUTE] wrote all_results.json ({len(seen_tasks)} seen tasks)")


if __name__ == "__main__":
    main()
