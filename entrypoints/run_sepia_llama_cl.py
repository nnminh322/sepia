#!/usr/bin/env python3
"""
SEPIA-R Continual Learning Training Script
==========================================
LLaMA GainLoRA + SEPIA-R router.

Key differences from run_llama_gainlora_cl.py:
  - SEPIA-R router: multi-prototype anchors, residual scorer, uncertainty gate
  - New args: srt_K_components, residual_lr, residual_epochs, lambda_anchor,
              eta_boundary, n_confident, n_boundary
  - Same training loop, same LoRA logic, same eval pipeline

Usage:
  deepspeed --num_gpus=1 run_sepia_llama_cl.py \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --data_dir ../root_gainlora/CL_Benchmark \
    --task_config_dir ../new_gainlora/configs/gen_script_superni_order1_llama_configs/task1572_samsum_summary \
    --output_dir outputs/logs_and_outputs/1-task1572_samsum_summary \
    --cur_task_id 0 \
    --task_order task1572_samsum_summary,task363_sst2_polarity_classification,... \
    --srt_K_components 3 \
    --residual_lr 1e-3 \
    --residual_epochs 5
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import pickle
import time
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    TrainingArguments,
    set_seed,
)

# ── sys.path setup ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[1]
CONTINUAL_DIR = ROOT_DIR.parent.parent
SRC_DIR = ROOT_DIR / "src"

for _p in [str(ROOT_DIR), str(SRC_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


def resolve_default_ds_config() -> str:
    candidates = [
        ROOT_DIR / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "new_gainlora" / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "root_gainlora" / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "origin_gainlora" / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "code_srt_sgwi_v1" / "configs" / "ds_configs" / "stage2.config",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[0])


def resolve_deepspeed_config_path(value: str | Path) -> str:
    path = Path(value).expanduser()
    if path.exists():
        return str(path.resolve())

    local_fallback = ROOT_DIR / "configs" / "ds_configs" / path.name
    if local_fallback.exists():
        print(
            f"[WARN] DeepSpeed config not found: {path}. "
            f"Using local fallback: {local_fallback}",
            flush=True,
        )
        return str(local_fallback.resolve())

    default_path = Path(resolve_default_ds_config()).expanduser()
    if default_path.exists():
        print(
            f"[WARN] DeepSpeed config not found: {path}. "
            f"Using default: {default_path}",
            flush=True,
        )
        return str(default_path.resolve())

    raise FileNotFoundError(
        f"DeepSpeed config not found: {path}. "
        f"Also missing local fallback: {local_fallback}"
    )


def _resolve_dataset_module_path() -> Path | None:
    env_path = os.environ.get("SEPIA_CL_DATASET_MODULE")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path).expanduser())

    candidates.extend(
        [
            CONTINUAL_DIR / "new_gainlora" / "src" / "cl_dataset.py",
            CONTINUAL_DIR / "new_llama_gainlora" / "src" / "cl_dataset.py",
            CONTINUAL_DIR / "root_gainlora" / "src" / "cl_dataset.py",
            CONTINUAL_DIR / "origin_gainlora" / "src" / "cl_dataset.py",
            CONTINUAL_DIR / "code_srt_sgwi_v1" / "src" / "cl_dataset.py",
        ]
    )

    for discovered in sorted(CONTINUAL_DIR.glob("*gainlora/src/cl_dataset.py")):
        if discovered not in candidates:
            candidates.append(discovered)

    for path in candidates:
        resolved = path.resolve()
        if resolved.exists():
            print(f"[DATASET] Using CL dataset module: {resolved}")
            return resolved

    searched = "\n".join(f"  - {p.resolve()}" for p in candidates)
    print(
        "[WARN] Could not locate cl_dataset.py for SEPIA/TIL. "
        "SuperNI-style data loader will be unavailable.\n"
        "Set SEPIA_CL_DATASET_MODULE=/abs/path/to/cl_dataset.py to enable it.\n"
        f"Searched paths:\n{searched}"
    )
    return None


DATASET_MODULE_PATH = _resolve_dataset_module_path()


def _load_module_from_file(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


if DATASET_MODULE_PATH is not None:
    _dataset_module = _load_module_from_file("new_llama_cl_dataset", DATASET_MODULE_PATH)
    CLConfig = _dataset_module.CLConfig
    CLInstructions = _dataset_module.CLInstructions
else:
    _dataset_module = None
    CLConfig = None
    CLInstructions = None

from src.sigroute.backbone.llama import LlamaForCausalLM
from src.sigroute.backbone.frozen import FrozenLlamaExtractor
from src.sigroute.trainer.causal_sgwi import SRTSGWITrainer
from src.sigroute.backbone.route_extractor import resolve_srt_profile
from src.sigroute.evaluation.metrics_text import (
    compute_grouped_metrics as compute_grouped_metrics_local,
    compute_metrics as compute_metrics_local,
)

import logging


# ─────────────────────────────────────────────────────────────────────────────
# Data loading (same as original)
# ─────────────────────────────────────────────────────────────────────────────

def build_splits(
    data_dir: Path,
    task_config_dir: Path,
    max_train_samples: int | None,
    max_eval_samples: int | None,
):
    train_samples = build_split_samples(data_dir, task_config_dir, "train", max_train_samples)
    dev_samples   = build_split_samples(data_dir, task_config_dir, "dev",   max_eval_samples)
    test_samples  = build_split_samples(data_dir, task_config_dir, "test",  None)
    return train_samples, dev_samples, test_samples


def build_split_samples(
    data_dir: Path,
    task_config_dir: Path,
    split_name: str,
    max_num_instances: int | None,
) -> list[dict]:
    if CLConfig is None or CLInstructions is None:
        raise RuntimeError(
            "CL dataset loader is unavailable because cl_dataset.py was not found. "
            "Set SEPIA_CL_DATASET_MODULE to cl_dataset.py."
        )
    task_configs = CLConfig.parse_task_config(str(task_config_dir))
    if task_configs is None:
        raise ValueError(f"Invalid task_config_dir: {task_config_dir}")
    builder = CLInstructions()
    samples = []
    for _, sample in builder._generate_examples(
        path=str(data_dir),
        task_config=task_configs[split_name],
        max_num_instances_per_task=max_num_instances,
        subset=split_name,
    ):
        samples.append(sample)
    return samples


def build_continual_eval_samples(
    data_dir: Path,
    task_config_base_dir: Path,
    task_names: list[str],
) -> list[dict]:
    samples: list[dict] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for task_name in task_names:
        task_config_dir = task_config_base_dir / task_name
        task_samples = build_split_samples(data_dir, task_config_dir, "test", None)
        for sample in task_samples:
            dataset_name = str(sample.get("Dataset", ""))
            instance = sample.get("Instance", {}) or {}
            instance_id = str(instance.get("id", ""))
            sentence = str(instance.get("sentence", ""))
            key = (dataset_name, instance_id, sentence)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            samples.append(sample)
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Collator
# ─────────────────────────────────────────────────────────────────────────────

class CLCausalTaskCollator:
    """
    Left-pads (prompt + target) for causal LM training.
    Returns input_ids_wo_label for SEPIA-R routing.
    """

    _bos_banner_shown = False  # one-shot [BOS-COLLATOR] proof line (see __init__)

    def __init__(
        self,
        tokenizer,
        max_source_length: int,
        max_target_length: int,
        srt_profile: str = "runtime_llama",
    ):
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.srt_profile = srt_profile
        self.srt_max_source_length, self.srt_add_special_tokens = resolve_srt_profile(
            srt_profile,
            max_source_length,
        )
        self.pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        # LLaMA-3 relies on the <bos> token as an attention sink and degrades without
        # it; the prompt is tokenized with add_special_tokens=False (no bos), so the
        # llama3 wrapper sets SEPIA_PREPEND_BOS=1 to restore it. No env (LLaMA-2 runs)
        # → off → byte-identical to before. Additive + gated.
        self.prepend_bos = (
            os.environ.get("SEPIA_PREPEND_BOS") == "1"
            and getattr(tokenizer, "bos_token_id", None) is not None
        )
        self.bos_id = getattr(tokenizer, "bos_token_id", None)
        # Loud, one-shot proof the NEW collator (with the BOS fix) is the one running.
        # If this line is absent from the log, the Kaggle snapshot's run_sepia_llama_cl.py
        # is STALE (old collator) → BOS is not applied no matter what the wrapper exports.
        if not CLCausalTaskCollator._bos_banner_shown:
            print(f"[BOS-COLLATOR] active: prepend_bos={self.prepend_bos} bos_id={self.bos_id} "
                  f"(SEPIA_PREPEND_BOS={os.environ.get('SEPIA_PREPEND_BOS')!r})", flush=True)
            CLCausalTaskCollator._bos_banner_shown = True

    def __call__(self, features):
        prepared = []
        max_full_len = 0
        max_src_len = 0
        max_srt_len = 0

        for feature in features:
            instance = feature["Instance"]
            prompt = instance["instruction"].format(instance["sentence"])
            target = instance["label"] + self.tokenizer.eos_token

            prompt_ids = self.tokenizer(
                prompt, add_special_tokens=False, truncation=True,
                max_length=self.max_source_length,
            )["input_ids"]
            if self.prepend_bos:                       # LLaMA-3: restore the <bos> sink
                prompt_ids = [self.bos_id] + prompt_ids
            srt_prompt_ids = self.tokenizer(
                prompt, add_special_tokens=self.srt_add_special_tokens,
                truncation=True, max_length=self.srt_max_source_length,
            )["input_ids"]
            target_ids = self.tokenizer(
                target, add_special_tokens=False, truncation=True,
                max_length=self.max_target_length,
            )["input_ids"]

            full_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids
            prepared.append((prompt_ids, srt_prompt_ids, full_ids, labels))
            max_full_len = max(max_full_len, len(full_ids))
            max_src_len = max(max_src_len, len(prompt_ids))
            max_srt_len = max(max_srt_len, len(srt_prompt_ids))

        batch_input_ids, batch_attn_mask, batch_labels = [], [], []
        batch_src_ids, batch_srt_ids = [], []

        for prompt_ids, srt_prompt_ids, full_ids, labels in prepared:
            full_pad = max_full_len - len(full_ids)
            src_pad = max_src_len - len(prompt_ids)
            srt_pad = max_srt_len - len(srt_prompt_ids)

            batch_input_ids.append([self.pad_id] * full_pad + full_ids)
            batch_attn_mask.append([0] * full_pad + [1] * len(full_ids))
            batch_labels.append([-100] * full_pad + labels)
            batch_src_ids.append([self.pad_id] * src_pad + prompt_ids)
            batch_srt_ids.append([self.pad_id] * srt_pad + srt_prompt_ids)

        return {
            "input_ids":         torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask":    torch.tensor(batch_attn_mask,  dtype=torch.long),
            "labels":            torch.tensor(batch_labels,     dtype=torch.long),
            "input_ids_wo_label": torch.tensor(batch_src_ids, dtype=torch.long),
            "srt_input_ids":     torch.tensor(batch_srt_ids,   dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# LoRA weight helpers
# ─────────────────────────────────────────────────────────────────────────────

def lora_state_dict_A(model: nn.Module) -> dict:
    return {
        k: v.detach().clone().cpu()
        for k, v in model.named_parameters()
        if "lora_A" in k and "previous_lora_weights" not in k
    }


def lora_state_dict_B(model: nn.Module) -> dict:
    return {
        k: v.detach().clone().cpu()
        for k, v in model.named_parameters()
        if "lora_B" in k and "previous_lora_weights" not in k
    }


def _is_expected_custom_missing_key(name: str) -> bool:
    return (
        name.endswith("rotary_emb.inv_freq")
        or ".lora_q.lora_" in name
        or ".lora_v.lora_" in name
        or "prompt_key" in name
        or "trans_input" in name
        or "previous_lora_weights" in name
        or "previous_prompts_keys" in name
        or "previous_trans_input" in name
    )


def load_custom_llama_from_hf_checkpoint(
    model_name_or_path: str,
    config,
    prompt_config: dict,
    token,
    dtype: torch.dtype,
) -> tuple[LlamaForCausalLM, nn.Module]:
    hf_base_model = load_hf_causal_lm(
        model_name_or_path,
        token=token,
        dtype=dtype,
    )
    custom_config = copy.deepcopy(config)
    custom_config._attn_implementation = "eager"
    model = LlamaForCausalLM(custom_config, prompt_config)
    model = model.to(dtype=dtype)

    incompatible = model.load_state_dict(hf_base_model.state_dict(), strict=False)
    unexpected_missing = [
        name for name in incompatible.missing_keys
        if not _is_expected_custom_missing_key(name)
    ]
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Custom LLaMA weight load mismatch. "
            f"unexpected_missing={unexpected_missing}, "
            f"unexpected_keys={incompatible.unexpected_keys}"
        )
    print(
        f"[LOAD] HF checkpoint copied into custom LLaMA "
        f"(allowed_missing={len(incompatible.missing_keys)})"
    )
    return model, hf_base_model


def load_hf_causal_lm(model_name_or_path: str, token, dtype: torch.dtype):
    """Load HF causal LM across transformers versions using dtype/torch_dtype."""
    kwargs = {
        "token": token,
        "low_cpu_mem_usage": True,
        "use_safetensors": True,
    }
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            **kwargs,
        )
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            **kwargs,
        )


def attach_frozen_extractor(
    model: LlamaForCausalLM,
    model_name_or_path: str,
    token,
    dtype: torch.dtype,
) -> bool:
    """Attach frozen backbone extractor if missing. Returns True if attached."""
    if getattr(model.model, "encoder_frozen", None) is not None:
        return False

    print(f"[SIGROUTE] Loading frozen backbone from {model_name_or_path} …")
    frozen_backbone = load_hf_causal_lm(
        model_name_or_path,
        token=token,
        dtype=dtype,
    )
    frozen_decoder = (
        frozen_backbone.model
        if hasattr(frozen_backbone, "model")
        else frozen_backbone
    )
    model.model.encoder_frozen = FrozenLlamaExtractor(frozen_decoder)
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    model.model.encoder_frozen.to(device)
    del frozen_backbone
    print(f"[SIGROUTE] Frozen backbone attached (moved to {device}).")
    return True


def detach_frozen_extractor(model: LlamaForCausalLM) -> None:
    """Release frozen extractor to avoid carrying a second 7B model into training."""
    if getattr(model.model, "encoder_frozen", None) is None:
        return
    frozen = model.model.encoder_frozen
    model.model.encoder_frozen = None
    del frozen
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[SIGROUTE] Frozen backbone detached before training.")


def load_previous_lora(
    model: LlamaForCausalLM,
    previous_lora_path: str,
    config,
) -> None:
    """Load past LoRA checkpoints into previous_lora_weights_q/v slots."""
    paths = [p.strip() for p in previous_lora_path.split(",") if p.strip()]
    paths_reversed = list(reversed(paths))

    for i, path in enumerate(paths_reversed):
        lora_A = torch.load(
            os.path.join(path, "lora_weights_A.pt"),
            map_location="cpu", weights_only=True,
        )
        lora_B = torch.load(
            os.path.join(path, "lora_weights_B.pt"),
            map_location="cpu", weights_only=True,
        )
        for j in range(config.num_hidden_layers):
            attn = model.model.layers[j].self_attn
            attn.previous_lora_weights_q[i].lora_A.data.copy_(
                lora_A[f"model.layers.{j}.self_attn.lora_q.lora_A"]
            )
            attn.previous_lora_weights_q[i].lora_B.data.copy_(
                lora_B[f"model.layers.{j}.self_attn.lora_q.lora_B"]
            )
            attn.previous_lora_weights_v[i].lora_A.data.copy_(
                lora_A[f"model.layers.{j}.self_attn.lora_v.lora_A"]
            )
            attn.previous_lora_weights_v[i].lora_B.data.copy_(
                lora_B[f"model.layers.{j}.self_attn.lora_v.lora_B"]
            )
        print(f"[PREV-LORA] Loaded slot[{i}] ← {path}")

    for module in model.modules():
        for attr in ("previous_lora_weights_q", "previous_lora_weights_v"):
            prev = getattr(module, attr, None)
            if prev is not None:
                prev.to("cpu")
    print(f"[PREV-LORA] Moved {len(paths)} past adapters to CPU")


# ─────────────────────────────────────────────────────────────────────────────
# Generation / Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def generate_predictions_cl(
    model: LlamaForCausalLM,
    tokenizer,
    samples: list[dict],
    max_source_length: int,
    max_target_length: int,
    max_new_tokens: int,
    batch_size: int,
    desc: str = "Generating",
) -> tuple[list[str], list[str], list[int], float, int]:
    """
    Run generation with SEPIA-R routing.
    """
    model.eval()
    model.model.is_inference = True
    model.model._tokenizer = tokenizer

    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    collator = CLCausalTaskCollator(
        tokenizer,
        max_source_length,
        max_target_length,
        srt_profile=getattr(model.model, "srt_profile", "runtime_llama"),
    )

    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.max_length = None
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None
    gen_cfg.do_sample = False
    gen_cfg.num_beams = 1
    gen_cfg.repetition_penalty = 1.0
    gen_cfg.pad_token_id = tokenizer.pad_token_id
    gen_cfg.eos_token_id = tokenizer.eos_token_id
    gen_cfg.bos_token_id = tokenizer.bos_token_id
    gen_cfg.max_new_tokens = max_new_tokens
    gen_cfg.use_cache = True

    predictions: list[str] = []
    references: list[str] = []
    generated_lengths: list[int] = []
    total_steps = 0
    start_time = time.perf_counter()
    n_batches = math.ceil(len(samples) / batch_size)
    srt_routing_stats: dict = {}

    # SEPIA-R router status
    if hasattr(model.model, "srt_router") and model.model.srt_router is not None:
        router = model.model.srt_router
        print(f"  [SIGROUTE] router tasks={list(router.signatures.keys())}")
        print(f"  [SIGROUTE] task_id_to_idx={getattr(model.model, 'srt_task_id_to_idx', {})}")
        print(f"  [SIGROUTE] use_srt_routing={getattr(model.model, 'use_srt_routing', False)}")
        print(f"  [SIGROUTE] encoder_frozen={type(model.model.encoder_frozen).__name__ if model.model.encoder_frozen is not None else 'None'}")
    else:
        print("  [SIGROUTE] NO ROUTER FOUND!")

    for start in tqdm(range(0, len(samples), batch_size), total=n_batches, desc=desc):
        batch_samples = samples[start: start + batch_size]
        batch = collator(batch_samples)
        batch = {k: v.to(device) for k, v in batch.items()}
        refs = [s["Instance"]["label"] for s in batch_samples]
        input_length = batch["input_ids_wo_label"].shape[1]
        routing_input_ids = batch.get("srt_input_ids", batch["input_ids_wo_label"])

        model.reset_srt_debug_log()
        with torch.no_grad():
            generated = model.generate(
                input_ids=batch["input_ids_wo_label"],
                input_ids_wo_label=batch["input_ids_wo_label"],
                srt_input_ids=routing_input_ids,
                attention_mask=(batch["input_ids_wo_label"] != pad_id).long(),
                generation_config=gen_cfg,
            )

        total_steps += 1

        # SEPIA-R routing accuracy tracking
        srt_log = model.get_srt_debug_log()
        if srt_log:
            entry = srt_log[0]
            sample_count = min(len(batch_samples), int(entry.get("batch_size", len(batch_samples))))

            for sample_in_batch in range(sample_count):
                sample = batch_samples[sample_in_batch]
                gt_task = sample.get("Dataset", sample.get("Instance", {}).get("task", "unknown"))

                srt_preds = entry["srt_preds"]
                slot_idxs = entry["slot_idxs"]
                pred_task_str = srt_preds[sample_in_batch]
                pred_slot = slot_idxs[sample_in_batch]
                tid_map = entry["task_id_to_idx"]
                idx_to_tid = {v: k for k, v in tid_map.items()}
                slot_task = idx_to_tid.get(pred_slot, f"unknown_slot{pred_slot}")

                dists = entry.get("dists", {})
                if isinstance(dists, dict):
                    best_d = dists.get(gt_task, [[0.0]] * len(batch_samples))[sample_in_batch] \
                        if isinstance(dists.get(gt_task), list) else 0.0
                    conf = entry.get("confidence", [0.0] * len(batch_samples))
                    if isinstance(conf, list):
                        conf = conf[sample_in_batch]
                else:
                    best_d = 0.0
                    conf = 0.0

                label_correct = (pred_task_str == gt_task)
                slot_correct = (slot_task == gt_task)

                gt_key = gt_task
                if gt_key not in srt_routing_stats:
                    srt_routing_stats[gt_key] = {
                        "slot_correct": 0, "label_correct": 0,
                        "disagree": 0, "total": 0, "slots": {},
                    }
                srt_routing_stats[gt_key]["total"] += 1
                if slot_correct:
                    srt_routing_stats[gt_key]["slot_correct"] += 1
                if label_correct:
                    srt_routing_stats[gt_key]["label_correct"] += 1
                if label_correct != slot_correct:
                    srt_routing_stats[gt_key]["disagree"] += 1
                slot_key = f"slot{pred_slot}"
                srt_routing_stats[gt_key]["slots"][slot_key] = \
                    srt_routing_stats[gt_key]["slots"].get(slot_key, 0) + 1

        for generated_ids, reference in zip(generated, refs):
            completion_ids = generated_ids[input_length:]
            generated_lengths.append(int((completion_ids != pad_id).sum().item()))
            prediction = tokenizer.decode(
                completion_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()
            predictions.append(prediction)
            references.append(reference.strip())

    model.model.is_inference = False

    # SigRoute routing accuracy summary
    if srt_routing_stats:
        box_width = 98
        print()
        print("  ┌" + "─" * box_width + "┐")
        print("  │           SIGROUTE ROUTING ACCURACY SUMMARY" + " " * (box_width - 47) + "│")
        print("  ├" + "─" * box_width + "┤")
        overall_slot_correct = overall_label_correct = overall_disagree = overall_total = 0
        for gt_key, stats in sorted(srt_routing_stats.items()):
            slot_acc = stats["slot_correct"] / stats["total"] * 100 if stats["total"] > 0 else 0.0
            label_acc = stats["label_correct"] / stats["total"] * 100 if stats["total"] > 0 else 0.0
            overall_slot_correct += stats["slot_correct"]
            overall_label_correct += stats["label_correct"]
            overall_disagree += stats["disagree"]
            overall_total += stats["total"]
            slot_dist = "  ".join([f"{k}={v}" for k, v in sorted(stats["slots"].items())])
            line = (
                f"  │  GT={gt_key[:32]:32s}  "
                f"slot_acc={slot_acc:5.1f}%  "
                f"label_acc={label_acc:5.1f}%  "
                f"disagree={stats['disagree']:3d}  "
                f"[{slot_dist[:18]}]"
            )
            print(line + " " * max(0, box_width + 3 - len(line)) + "│")
        overall_slot_acc = overall_slot_correct / overall_total * 100 if overall_total > 0 else 0.0
        overall_label_acc = overall_label_correct / overall_total * 100 if overall_total > 0 else 0.0
        macro_slot_acc = (
            sum(stats["slot_correct"] / stats["total"] for stats in srt_routing_stats.values())
            / len(srt_routing_stats) * 100
        )
        macro_label_acc = (
            sum(stats["label_correct"] / stats["total"] for stats in srt_routing_stats.values())
            / len(srt_routing_stats) * 100
        )
        print("  ├" + "─" * box_width + "┤")
        summary_line = (
            f"  │  OVERALL: slot_acc={overall_slot_acc:5.1f}% ({overall_slot_correct:3d}/{overall_total:3d})  "
            f"label_acc={overall_label_acc:5.1f}% ({overall_label_correct:3d}/{overall_total:3d})  "
            f"disagree={overall_disagree:3d}"
        )
        print(summary_line + " " * max(0, box_width + 3 - len(summary_line)) + "│")
        macro_line = (
            f"  │  MACRO:   slot_acc={macro_slot_acc:5.1f}%  "
            f"label_acc={macro_label_acc:5.1f}%"
        )
        print(macro_line + " " * max(0, box_width + 3 - len(macro_line)) + "│")
        print("  └" + "─" * box_width + "┘")
    else:
        print("  [SIGROUTE] No routing data captured.")
    # ── END SEPIA-R SUMMARY ───────────────────────────────────────────────

    runtime = time.perf_counter() - start_time
    return predictions, references, generated_lengths, runtime, total_steps


def evaluate_split_cl(
    model, tokenizer, samples,
    max_source_length, max_target_length, max_new_tokens, batch_size,
    split_name, group_names: list[str] | None = None,
    display_name: str | None = None,
) -> dict:
    predictions, references, generated_lengths, _, _ = generate_predictions_cl(
        model, tokenizer, samples, max_source_length, max_target_length, max_new_tokens, batch_size,
        desc=display_name or f"Eval {split_name}",
    )
    legacy_metrics = compute_metrics_local(predictions, references)
    metrics = {
        f"{split_name}_rougeL": legacy_metrics["eval_rougeL"],
        f"{split_name}_rouge1": legacy_metrics["rouge1"],
        f"{split_name}_exact_match": legacy_metrics["exact_match"],
        f"{split_name}_gen_len": round(float(np.mean(generated_lengths)) if generated_lengths else 0.0, 4),
        f"{split_name}_samples": len(references),
        f"{split_name}_predictions": predictions,
        f"{split_name}_references": references,
    }
    if group_names is not None:
        if len(group_names) != len(references):
            raise ValueError("group_names length must match samples length")
        grouped = compute_grouped_metrics_local(predictions, references, group_names)
        metrics.update({f"{split_name}_{k}": v for k, v in grouped.items()})
    return metrics


def evaluate_continual_split_cl_legacy(
    model, tokenizer, samples,
    max_source_length, max_target_length, max_new_tokens, batch_size,
    seen_task_names: list[str],
    epoch: float | None = None, global_step: int | None = None,
) -> dict:
    predictions, references, generated_lengths, runtime, total_steps = generate_predictions_cl(
        model, tokenizer, samples, max_source_length, max_target_length, max_new_tokens, batch_size,
        desc="Continual predict",
    )
    metrics = compute_metrics_local(predictions, references)
    metrics = {f"predict_{key}": value for key, value in metrics.items()}
    metrics["predict_gen_len"] = round(float(np.mean(generated_lengths)) if generated_lengths else 0.0, 4)
    metrics["predict_runtime"] = float(runtime)
    metrics["predict_samples"] = len(references)
    metrics["predict_samples_per_second"] = round(len(references) / max(runtime, 1e-9), 3)
    metrics["predict_steps_per_second"] = round(total_steps / max(runtime, 1e-9), 3)
    if epoch is not None:
        metrics["epoch"] = float(epoch)
    if global_step is not None:
        metrics["predict_global_step"] = int(global_step)
    task_groups = [sample["Task"] for sample in samples]
    dataset_groups = [sample["Dataset"] for sample in samples]
    metrics.update({f"predict_{k}": v for k, v in
        compute_grouped_metrics_local(predictions, references, task_groups).items()})
    metrics.update({f"predict_{k}": v for k, v in
        compute_grouped_metrics_local(predictions, references, dataset_groups).items()})
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continual Learning (LLaMA GainLoRA + SEPIA-R/T-BDPEN router)"
    )

    # ── Model ──────────────────────────────────────────────────────────────
    parser.add_argument("--model_name_or_path", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.0)

    # ── Paths ──────────────────────────────────────────────────────────────
    parser.add_argument("--data_dir", type=Path,
        # was the sibling repo CONTINUAL_DIR/root_gainlora (absent); data now lives in <repo>/data/
        default=ROOT_DIR / "data/CL_Benchmark")
    parser.add_argument("--task_config_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path,
        default=ROOT_DIR / "outputs/logs_and_outputs" / "sepia_llama_cl")

    # ── CL ─────────────────────────────────────────────────────────────────
    parser.add_argument("--cur_task_id", type=int, required=True)
    parser.add_argument("--task_order", type=str, required=True)
    parser.add_argument("--previous_lora_path", type=str, default=None)
    parser.add_argument("--srt_load_path", type=str, default=None)

    # ── Router ─────────────────────────────────────────────────────────────
    parser.add_argument("--use_srt_router", action="store_true", default=True)
    parser.add_argument("--no_srt_router", dest="use_srt_router", action="store_false")
    parser.add_argument("--router_type", type=str, default="tbdpen",
        choices=["tbdpen", "sepia"],
        help="Router implementation: tbdpen=TIL geometric degradation, sepia=legacy SEPIA-R")
    # Default False: forcing K_c=1 collapses the signature to a single component
    # and short-circuits K_t = min(K_max, max(floor(N_t/n_min), 1)) from the
    # paper's signature section. The paper describes no such switch, so it cannot
    # be the default; it stays reachable as an ablation.
    parser.add_argument("--til_degradation", action="store_true", default=False,
        help="Ablation: force K_c=1 instead of the paper's K_t rule (default: False)")
    parser.add_argument("--no_til_degradation", dest="til_degradation", action="store_false",
        help="Allow multi-component T-BDPEN statistics instead of forcing K_c=1")
    parser.add_argument("--topology_k", type=int, default=4,
        help="Topological prototype graph degree for T-BDPEN (default: 4)")
    parser.add_argument("--energy_hidden", type=int, default=128,
        help="Hidden size of the T-BDPEN residual energy scorer (default: 128)")
    parser.add_argument("--boundary_condition_max", type=float, default=1e6,
        help="Max diagonal condition proxy for T-BDPEN boundary witnesses")
    parser.add_argument("--srt_shrinkage", type=str, default=None,
        choices=["ss_diag", "ridge", "lw"],
        help="Defaults to analytic ss_diag for T-BDPEN and ridge for legacy SEPIA")
    parser.add_argument("--srt_profile", type=str, default="runtime_llama",
        choices=["runtime_llama", "legacy_ablation"],
        help="Routing extractor profile")
    parser.add_argument("--srt_max_emb_samples", type=int, default=500)
    parser.add_argument("--srt_pca_components", type=int, default=None)
    parser.add_argument("--srt_skip_forward", action="store_true", default=False)
    # Router-specific
    parser.add_argument("--srt_K_components", type=int, default=5,
        help="K_max, the component budget per task signature (paper: 5)")
    parser.add_argument("--residual_lr", type=float, default=1e-3,
        help="Learning rate for residual scorer (default: 1e-3)")
    parser.add_argument("--residual_epochs", type=int, default=5,
        help="Epochs for residual training after each task (default: 5)")
    parser.add_argument("--lambda_anchor", type=float, default=0.5,
        help="Anchor preservation loss weight (default: 0.5)")
    parser.add_argument("--eta_boundary", type=float, default=0.5,
        help="Boundary loss weight (default: 0.5)")
    parser.add_argument("--n_confident", type=int, default=50,
        help="Pseudo-confident samples per component (default: 50)")
    parser.add_argument("--n_boundary", type=int, default=100,
        help="Pseudo-boundary samples per pair (default: 100)")

    # ── SGWI ───────────────────────────────────────────────────────────────
    parser.add_argument("--sgwi", action="store_true", default=True,
        help="Enable SGWI warm-init (default: True)")
    parser.add_argument("--no_sgwi", dest="sgwi", action="store_false",
        help="Disable SGWI warm-init (full_lora mode)")
    parser.add_argument("--sgwi_forward_extract", action="store_true", default=False,
        help="Opt-in: load a frozen backbone before training to extract SGWI embeddings when no cache is used")

    # ── Data ───────────────────────────────────────────────────────────────
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_source_length", type=int, default=1024)
    parser.add_argument("--max_target_length", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=50)

    # ── Training ───────────────────────────────────────────────────────────
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--num_train_epochs", type=float, default=100)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--deepspeed", type=str, default=resolve_default_ds_config())
    parser.add_argument("--use_auth_token", action="store_true")
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=-1)

    args = parser.parse_args()
    if args.srt_shrinkage is None:
        args.srt_shrinkage = "ss_diag" if args.router_type == "tbdpen" else "ridge"
    elif args.router_type == "sepia" and args.srt_shrinkage == "ss_diag":
        parser.error(
            "--srt_shrinkage ss_diag is implemented only by T-BDPEN; "
            "use --srt_shrinkage ridge with --router_type sepia"
        )
    return args


def make_training_arguments(**kwargs) -> TrainingArguments:
    """Create TrainingArguments across transformers versions."""
    try:
        return TrainingArguments(**kwargs)
    except TypeError as exc:
        message = str(exc)
        if "eval_strategy" in message and "eval_strategy" in kwargs:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
            return TrainingArguments(**kwargs)
        raise


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    args.deepspeed = resolve_deepspeed_config_path(args.deepspeed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    task_order = args.task_order.split(",")
    cur_task_id = args.cur_task_id
    cur_task = task_order[cur_task_id]
    run_name = f"{cur_task_id}-{cur_task}"

    print(f"\n{'='*60}")
    print(f"[ROUTER] Task {cur_task_id}: {cur_task}")
    print(f"[ROUTER] Task order ({len(task_order)} tasks): {task_order}")
    print(f"[ROUTER] previous_lora_path: {args.previous_lora_path}")
    print(f"[ROUTER] srt_load_path:     {args.srt_load_path}")
    print(f"[ROUTER] router_type:       {args.router_type}")
    print(f"[ROUTER] til_degradation:   {args.til_degradation}")
    print(f"[ROUTER] sgwi:              {args.sgwi}")
    print(f"[ROUTER] K_components:      {args.srt_K_components}")
    print(f"[ROUTER] topology_k:        {args.topology_k}")
    print(f"[ROUTER] residual_lr:       {args.residual_lr}")
    print(f"[ROUTER] residual_epochs:   {args.residual_epochs}")
    print(f"{'='*60}\n")

    token = True if args.use_auth_token else None
    dtype = torch.bfloat16 if args.bf16 else torch.float32

    # ── Tokenizer ──────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=(os.environ.get("SEPIA_TOKENIZER_USE_FAST") == "1"),
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.bos_token
    tokenizer.padding_side = "left"

    # ── AutoConfig ───────────────────────────────────────────────────────────
    config = AutoConfig.from_pretrained(args.model_name_or_path, token=token)
    config.pad_token_id = tokenizer.pad_token_id
    config.use_cache = False

    # ── Data ───────────────────────────────────────────────────────────────
    train_samples, dev_samples, test_samples = build_splits(
        data_dir=args.data_dir,
        task_config_dir=args.task_config_dir,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )
    print(f"Train/dev/test: {len(train_samples)}/{len(dev_samples)}/{len(test_samples)}")
    train_dataset = Dataset.from_list(train_samples)
    eval_dataset = Dataset.from_list(dev_samples)
    collator = CLCausalTaskCollator(
        tokenizer=tokenizer,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        srt_profile=args.srt_profile,
    )

    # ── prompt_config for LlamaForCausalLM ────────────────────────────────
    prev_lora_path = args.previous_lora_path
    prompt_config = {
        "run_single": False,
        "previous_lora_path": prev_lora_path,
        "previous_prompt_key_path": None,
        "task_id": cur_task_id,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "trans_hidden_dim": 100,
        "attn_temperature": 1,
        "mlp_hidden_dim": 800,
        "seq_len": args.max_source_length,
        "load_checkpoint_from": None,
    }

    # ── Load model ─────────────────────────────────────────────────────────
    model, hf_base_model = load_custom_llama_from_hf_checkpoint(
        model_name_or_path=args.model_name_or_path,
        config=config,
        prompt_config=prompt_config,
        token=token,
        dtype=dtype,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.model.srt_profile = args.srt_profile

    # Re-initialize LoRA params
    _n_reinit = 0
    for module in model.modules():
        if (
            hasattr(module, "lora_A")
            and hasattr(module, "lora_B")
            and hasattr(module, "reset_parameters")
            and "previous_lora_weights" not in type(module).__module__
        ):
            module.reset_parameters()
            nn.init.zeros_(module.lora_B)
            _n_reinit += 1
    print(f"[FIX] Re-initialized lora_A/B in {_n_reinit} LoRA layers")

    # Re-init trans_input and prompt_key
    if hasattr(model.model, "trans_input"):
        for layer in model.model.trans_input:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
    if hasattr(model.model, "prompt_key"):
        nn.init.uniform_(model.model.prompt_key.data, -1.0, 1.0)
        print("[FIX] Re-initialized prompt_key ~ U(-1,1)")

    # n_slots fix
    if model.model.previous_prompts_keys is None and prev_lora_path:
        n_prev = len([p for p in prev_lora_path.split(",") if p.strip()])
        model.model.previous_prompts_keys = nn.Parameter(
            torch.zeros(n_prev, config.hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        print(f"[FIX] n_slots: dummy previous_prompts_keys shape=({n_prev}, {config.hidden_size})")

    del hf_base_model

    # ── Load previous LoRA adapters ────────────────────────────────────────
    if prev_lora_path:
        load_previous_lora(model, prev_lora_path, config)

    # ── Freeze all; unfreeze current LoRA ─────────────────────────────────
    for name, param in model.named_parameters():
        param.requires_grad = False
        if (
            ("lora" in name and "previous_lora_weights" not in name)
            or ("trans_input" in name and "previous_trans_input" not in name)
            or "prompt_key" in name
        ):
            param.requires_grad = True

    # Upcast trainable params to fp32
    _n_upcast = 0
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
            _n_upcast += 1
    if _n_upcast:
        print(f"[FIX] Upcast {_n_upcast} trainable tensors to fp32")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable/1e6:.3f}M / {total/1e6:.3f}M ({100*trainable/total:.2f}%)")

    # ── Generation config ──────────────────────────────────────────────────
    if not hasattr(model, "generation_config") or model.generation_config is None:
        model.generation_config = GenerationConfig.from_model_config(model.config)
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.bos_token_id = tokenizer.bos_token_id

    # ── TrainingArguments ──────────────────────────────────────────────────
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    step_per_epoch = math.ceil(
        len(train_dataset)
        / (args.per_device_train_batch_size * world_size * args.gradient_accumulation_steps)
    )
    eval_steps = max(1, 5 * step_per_epoch)
    print(f"[TRAIN] step_per_epoch={step_per_epoch}, eval_steps={eval_steps}")

    training_args = make_training_arguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        logging_strategy="steps",
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        bf16=args.bf16,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        gradient_checkpointing=args.gradient_checkpointing,
        deepspeed=args.deepspeed,
        optim="adamw_torch",
        ddp_find_unused_parameters=False,
        run_name=run_name,
    )

    # ── SRTSGWITrainer (with router) ──────────────────────────────────────
    trainer = SRTSGWITrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        cur_task_id=cur_task_id,
        task_order=task_order,
        sgwi=args.sgwi,
        srt_shrinkage=args.srt_shrinkage,
        srt_max_emb_samples=args.srt_max_emb_samples,
        srt_load_path=args.srt_load_path,
        srt_skip_forward=args.srt_skip_forward,
        srt_pca_components=getattr(args, "srt_pca_components", None),
        srt_profile=args.srt_profile,
        router_type=args.router_type,
        til_degradation=args.til_degradation,
        topology_k=args.topology_k,
        boundary_condition_max=args.boundary_condition_max,
        energy_hidden=args.energy_hidden,
        # Router-specific
        srt_K_components=args.srt_K_components,
        residual_lr=args.residual_lr,
        residual_epochs=args.residual_epochs,
        lambda_anchor=args.lambda_anchor,
        eta_boundary=args.eta_boundary,
        n_confident=args.n_confident,
        n_boundary=args.n_boundary,
        # In-training eval
        dev_samples=dev_samples,
        tokenizer=tokenizer,
        max_source_length=args.max_source_length,
        max_new_tokens=args.max_new_tokens,
        eval_batch_size=args.per_device_eval_batch_size,
    )

    # ── Pre-training: SGWI warm-init ───────────────────────────────────────
    pretrain_frozen_attached = False
    if (
        args.use_srt_router
        and args.sgwi
        and cur_task_id > 0
        and not args.srt_skip_forward
        and args.sgwi_forward_extract
        and getattr(model.model, "encoder_frozen", None) is None
    ):
        pretrain_frozen_attached = attach_frozen_extractor(
            model,
            args.model_name_or_path,
            token=token,
            dtype=dtype,
        )
    elif args.sgwi and cur_task_id > 0 and not args.srt_skip_forward:
        print(
            "[SIGROUTE-WARMINIT] No pre-training frozen extractor loaded by default. "
            "Use --sgwi_forward_extract to enable forward extraction, or --srt_skip_forward with cache."
        )
    trainer.get_reg_matrix()
    if pretrain_frozen_attached:
        detach_frozen_extractor(model)

    # ── Signature BEFORE training (main.tex:458-461) ───────────────────────
    # "At stage t, SigRoute first encodes the current data and fits the
    #  augmented signature: the k-means partition, the shrunken Student-t
    #  marginals, and the low-rank dependence factor of each component. The raw
    #  embeddings are then discarded. Next, it trains the new expert f_t."
    # This path used to fit the signature only inside on_task_end() AFTER
    # trainer.train(), i.e. the reverse of the paper's stage order. The encoder
    # is h_theta, which "excludes all task adapters and remains frozen
    # throughout the sequence" (main.tex:225) — FrozenLlamaExtractor is a
    # separate adapter-free backbone copy — so the fitted signature does not
    # depend on when it is computed; only the stage order was wrong.
    # Placed after get_reg_matrix() so SGWI warm-init still sees only the
    # tasks u<t it saw before.
    if args.use_srt_router:
        signature_frozen_attached = False
        if not args.srt_skip_forward:
            signature_frozen_attached = attach_frozen_extractor(
                model, args.model_name_or_path, token=token, dtype=dtype,
            )
        print(f"[SIGROUTE-SIGNATURE] Fitting signature for '{cur_task}' before expert training "
              f"(main.tex:458-461)")
        trainer._compute_and_store_signature(cur_task)
        if signature_frozen_attached:
            # Discard the extractor (and with it the raw embeddings) before
            # training, mirroring main.tex:460 "The raw embeddings are then
            # discarded."
            detach_frozen_extractor(model)
        if str(cur_task) in getattr(trainer.srt_router, "signatures", {}):
            # The task-t signature is now fitted, and main.tex:462 keeps it
            # fixed from here on ("Finally, SigRoute freezes f_t and retains the
            # signature"). Retire on_task_end()'s own fit so the signature is
            # produced exactly once, in the paper's stage position. The fit is a
            # pure function of the adapter-free embeddings, so this changes no
            # stored value; it only removes the out-of-order repetition.
            # on_task_end() still trains the energy residual and wires routing.
            trainer._compute_and_store_signature = lambda _task_id: None
        else:
            print("[SIGROUTE-SIGNATURE] WARNING: no pre-training embeddings; "
                  "falling back to the post-training fit inside on_task_end()")

    # ── Training ───────────────────────────────────────────────────────────
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

    train_result = trainer.train()
    train_metrics = train_result.metrics
    train_metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", train_metrics)

    # ── Restore best checkpoint ────────────────────────────────────────────
    best_rougeL = trainer.restore_best_model()

    # ── Save LoRA weights ───────────────────────────────────────────────────
    save_path = args.output_dir / "saved_weights"
    save_path.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict_A(model), str(save_path / "lora_weights_A.pt"))
    torch.save(lora_state_dict_B(model), str(save_path / "lora_weights_B.pt"))
    print(f"[SAVE] LoRA weights → {save_path}")

    # ── Post-training: attach frozen backbone + SEPIA-R signature ───────────
    if args.use_srt_router:
        attach_frozen_extractor(
            model,
            args.model_name_or_path,
            token=token,
            dtype=dtype,
        )

    trainer.on_task_end(cur_task)
    trainer.save_srt_signatures(str(save_path))

    # ── Evaluation ─────────────────────────────────────────────────────────
    model.config.use_cache = True
    logger = logging.getLogger(__name__)
    print("*** Prediction ***")
    logger.info("*** Prediction ***")

    eval_task_pos = task_order.index(cur_task)
    seen_task_names = task_order[: eval_task_pos + 1]
    continual_samples = build_continual_eval_samples(
        args.data_dir,
        args.task_config_dir.parent,
        seen_task_names,
    )
    continual_metrics = evaluate_continual_split_cl_legacy(
        model, tokenizer, continual_samples,
        args.max_source_length, args.max_target_length, args.max_new_tokens,
        args.per_device_eval_batch_size, seen_task_names,
        epoch=float(getattr(trainer.state, "epoch", 0.0) or 0.0),
        global_step=int(getattr(trainer.state, "global_step", 0) or 0),
    )

    if not prompt_config["run_single"]:
        attention_weights = getattr(getattr(trainer.model, "encoder", None), "all_attn_weights", None)
        if attention_weights is not None:
            with open(os.path.join(save_path, "attention_weights.pkl"), "wb") as f:
                all_2d = [x for x in attention_weights if getattr(x, "ndim", 0) == 2]
                if all_2d:
                    attn_w = np.array(np.concatenate(all_2d)).mean(axis=0)
                    print(f"{'*'*20} Saving Attention Weights {'*'*20}")
                    print(attn_w)
                    pickle.dump(attn_w, f)
                else:
                    pickle.dump({}, f)

    trainer.log(continual_metrics)
    trainer.log_metrics("predict", continual_metrics)

    all_results_path = args.output_dir / "all_results.json"
    all_results = {
        k: v for k, v in continual_metrics.items()
        if not k.endswith("_predictions") and not k.endswith("_references")
    }
    if train_metrics:
        for key, value in train_metrics.items():
            if key.startswith("train_") or key == "total_flos":
                all_results[key] = value
    with open(all_results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    outputs_dir = args.output_dir.parent
    with open(os.path.join(outputs_dir, "task_order.txt"), "w") as f:
        f.write(args.task_order)


if __name__ == "__main__":
    main()
