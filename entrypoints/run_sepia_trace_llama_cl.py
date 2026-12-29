#!/usr/bin/env python3
"""TRACE continual-learning runner for sepia/TIL.

This reuses the existing LLaMA GainLoRA + TIL router implementation and swaps in
TRACE/SEEKR-compatible data loading and task-specific metrics.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
CONTINUAL_DIR = ROOT_DIR.parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

_LIGHTWEIGHT_BOOTSTRAP = (
    "--score_only" in sys.argv
    or "--help" in sys.argv
    or "-h" in sys.argv
)

if _LIGHTWEIGHT_BOOTSTRAP:
    torch = None
    nn = None
    Dataset = None
    AutoConfig = None
    AutoTokenizer = None
    GenerationConfig = None
    tqdm = None
    SRTSGWITrainer = object

    def set_seed(seed: int) -> None:
        return None
else:
    import torch
    import torch.nn as nn
    from datasets import Dataset
    from tqdm.auto import tqdm
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig, set_seed

    from run_sepia_llama_cl import (  # noqa: E402
        CLCausalTaskCollator,
        attach_frozen_extractor,
        detach_frozen_extractor,
        generate_predictions_cl,
        load_custom_llama_from_hf_checkpoint,
        load_previous_lora,
        make_training_arguments,
    )
    from src.sigroute.trainer.causal_sgwi import SRTSGWITrainer  # noqa: E402
    from src.sigroute.trainer.causal import (  # noqa: E402
        IndexedTraceCollator,
        TBDPENExpertConfig,
        TBDPENGuidedExpertMixin,
    )
from src.sigroute.evaluation.checkpointing import (  # noqa: E402
    checkpoint_complete,
    current_adapter_state_dict,
    load_minimal_adapter_checkpoint,
    load_named_parameter_state,
    prediction_file_complete,
    save_minimal_adapter_checkpoint,
    write_manifest,
)
from src.sigroute.evaluation.metrics_trace import (  # noqa: E402
    TRACE_TASK_METRICS,
    build_prediction_payload,
    evaluate_task,
    evaluate_prediction_file,
    main_task_score,
    resolve_trace_order,
    summarize_prediction_dir,
    write_summary,
)


def log(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def _mean(values: list[float] | list[int]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def resolve_default_ds_config() -> str:
    candidates = [
        ROOT_DIR / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "new_gainlora" / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "root_gainlora" / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "origin_gainlora" / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "code_srt_sgwi_v1" / "configs" / "ds_configs" / "stage2.config",
        CONTINUAL_DIR / "sepia" / "new_gainlora" / "configs" / "ds_configs" / "stage2.config",
        ROOT_DIR.parent / "new_gainlora" / "configs" / "ds_configs" / "stage2.config",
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


TRACE_SPLIT_FILES = {
    "train": ("train.json",),
    "dev": ("eval.json", "dev.json", "validation.json"),
    "test": ("test.json",),
}


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as fin:
            return json.load(fin)
    except json.JSONDecodeError as exc:
        size = path.stat().st_size if path.exists() else 0
        with path.open("rb") as fin:
            prefix = fin.read(120)
        preview = prefix.decode("utf-8", errors="replace").replace("\n", "\\n")
        raise ValueError(
            f"Invalid JSON file: {path} (size={size} bytes, first_bytes={preview!r})"
        ) from exc


def _as_records(data: Any, path: Path) -> list[dict]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "instances", "Instances", "records"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(f"Unsupported TRACE JSON structure in {path}")


def _first_existing_split_file(task_dir: Path, split: str) -> Path:
    for filename in TRACE_SPLIT_FILES[split]:
        path = task_dir / filename
        if path.exists():
            return path
    expected = ", ".join(TRACE_SPLIT_FILES[split])
    raise FileNotFoundError(f"No {split} split found under {task_dir}; expected one of: {expected}")


def _get_text(record: dict, keys: tuple[str, ...], default: str = "") -> str:
    for key in keys:
        if key in record and record[key] is not None:
            value = record[key]
            if isinstance(value, list):
                return str(value[0]) if value else default
            return str(value)
    return default


def _trace_record_to_sample(record: dict, task_name: str, idx: int, split: str) -> dict:
    prompt = _get_text(record, ("prompt", "source", "input", "question"))
    answer = _get_text(record, ("answer", "label", "target", "gold", "reference", "output"))
    if not prompt:
        raise ValueError(f"TRACE sample {task_name}/{split}[{idx}] has no prompt/input field")
    return {
        "Task": "TRACE",
        "Dataset": task_name,
        "subset": split,
        "Instance": {
            "id": str(record.get("id", idx)),
            "sentence": prompt,
            "label": answer,
            "ground_truth": answer,
            "instruction": "{0}",
        },
    }


def build_trace_split_samples(
    data_dir: Path,
    task_name: str,
    split: str,
    max_num_instances: int | None,
) -> list[dict]:
    task_dir = data_dir / task_name
    if not task_dir.exists():
        raise FileNotFoundError(f"TRACE task directory not found: {task_dir}")
    split_path = _first_existing_split_file(task_dir, split)
    log(f"[DATA] Loading {task_name}/{split} from {split_path}")
    data = _read_json(split_path)
    
    # Check if this is a SuperNI task file
    is_superni = isinstance(data, dict) and "Definition" in data and "Instances" in data
    
    if is_superni:
        definition_val = data["Definition"]
        if isinstance(definition_val, list):
            definition = definition_val[0].strip() if definition_val else ""
        else:
            definition = str(definition_val).strip()
        
        instruction = f"Definition: {definition}\n\nNow complete the following example -\nInput: {{0}}\nOutput: "
        
        records = data["Instances"]
        if max_num_instances is not None:
            records = records[:max_num_instances]
            
        import random
        samples = []
        for idx, record in enumerate(records):
            prompt = record.get("input", "")
            output_val = record.get("output", "")
            if isinstance(output_val, list):
                if len(output_val) > 0:
                    label = output_val[random.randint(0, len(output_val) - 1)]
                else:
                    label = ""
            else:
                label = str(output_val)
                
            samples.append({
                "Task": "CL",
                "Dataset": task_name,
                "subset": split,
                "Instance": {
                    "id": str(record.get("id", idx)),
                    "sentence": prompt,
                    "label": label,
                    "ground_truth": label,
                    "instruction": instruction,
                }
            })
        return samples
    else:
        records = _as_records(data, split_path)
        if max_num_instances is not None:
            records = records[:max_num_instances]
        return [
            _trace_record_to_sample(record, task_name, idx, split)
            for idx, record in enumerate(records)
        ]


def build_trace_splits(
    data_dir: Path,
    task_name: str,
    max_train_samples: int | None,
    max_eval_samples: int | None,
) -> tuple[list[dict], list[dict], list[dict]]:
    train_samples = build_trace_split_samples(data_dir, task_name, "train", max_train_samples)
    dev_samples = build_trace_split_samples(data_dir, task_name, "dev", max_eval_samples)
    test_samples = build_trace_split_samples(data_dir, task_name, "test", None)
    log(
        f"[DATA] {task_name}: train={len(train_samples)}, "
        f"dev={len(dev_samples)}, test={len(test_samples)}"
    )
    return train_samples, dev_samples, test_samples


def build_continual_trace_eval_samples(
    data_dir: Path,
    task_names: list[str],
    split: str = "test",
) -> list[dict]:
    samples: list[dict] = []
    for task_name in task_names:
        samples.extend(build_trace_split_samples(data_dir, task_name, split, None))
    return samples


def render_prompt(sample: dict) -> str:
    instance = sample["Instance"]
    return instance["instruction"].format(instance["sentence"])


class TraceSRTSGWITrainer(SRTSGWITrainer):
    """SRTSGWITrainer with TRACE task-specific dev metric selection."""

    def __init__(
        self,
        *args,
        trace_task_name: str,
        trace_postprocess: bool = True,
        trace_early_stopping_patience: int = 0,
        trace_early_stopping_min_delta: float = 0.0,
        trace_eval_start_epoch: float = 0.0,
        **kwargs,
    ):
        self.trace_task_name = trace_task_name
        self.trace_postprocess = trace_postprocess
        self.trace_early_stopping_patience = int(trace_early_stopping_patience)
        self.trace_early_stopping_min_delta = float(trace_early_stopping_min_delta)
        self.trace_eval_start_epoch = float(trace_eval_start_epoch)
        self._trace_eval_no_improve = 0
        super().__init__(*args, **kwargs)
        self._best_adapter_state: dict[str, Any] | None = None

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        if not self.dev_samples or self.tokenizer is None:
            return {}
        current_epoch = float(self.state.epoch or 0.0)
        if self.trace_eval_start_epoch > 0 and current_epoch + 1e-9 < self.trace_eval_start_epoch:
            log(
                "  [TRACE-EVAL] Skipping dev eval before start epoch: "
                f"epoch={current_epoch:.4f}, start={self.trace_eval_start_epoch:g}"
            )
            return {}

        model = self.model
        model.eval()
        core = getattr(model, "model", None)
        prev_use_srt = getattr(core, "use_srt_routing", False) if core is not None else False
        prev_model_use_cache = getattr(model.config, "use_cache", None)
        model.config.use_cache = True
        if core is not None:
            core.use_srt_routing = False
        device = next(model.parameters()).device
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

        predictions: list[str] = []
        references: list[str] = []
        prompts_all: list[str] = []

        n_batches = math.ceil(len(self.dev_samples) / self.eval_batch_size)
        step = self.state.global_step
        try:
            for start in tqdm(
                range(0, len(self.dev_samples), self.eval_batch_size),
                total=n_batches,
                desc=f"TRACE eval @ step {step}",
                leave=False,
            ):
                batch = self.dev_samples[start : start + self.eval_batch_size]
                prompts = [render_prompt(s) for s in batch]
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
                gen_cfg.use_cache = True

                with torch.no_grad():
                    generated = model.generate(
                        input_ids=encoded["input_ids"],
                        input_ids_wo_label=encoded["input_ids"],
                        srt_input_ids=encoded["input_ids"],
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
                prompts_all.extend(prompts)
        finally:
            if core is not None:
                core.use_srt_routing = prev_use_srt
            if prev_model_use_cache is not None:
                model.config.use_cache = prev_model_use_cache
            model.train()

        task_metrics = evaluate_task(
            self.trace_task_name,
            predictions,
            references,
            prompts_all,
            postprocess=self.trace_postprocess,
        )
        trace_score = main_task_score(self.trace_task_name, task_metrics) * 100.0
        main_metric_key = TRACE_TASK_METRICS.get(self.trace_task_name, "rouge-L")
        metrics = {
            f"{metric_key_prefix}_trace_score": round(trace_score, 4),
            f"{metric_key_prefix}_{main_metric_key}": round(float(task_metrics[main_metric_key]), 4),
        }

        improved = trace_score > self._best_eval_rougeL + self.trace_early_stopping_min_delta
        if improved:
            self._best_eval_rougeL = trace_score
            self._trace_eval_no_improve = 0
            self._best_adapter_state = current_adapter_state_dict(self.model)
            self._best_lora_A_state = {
                k: v
                for k, v in self._best_adapter_state.items()
                if "lora_A" in k and "previous_lora_weights" not in k
            }
            self._best_lora_B_state = {
                k: v
                for k, v in self._best_adapter_state.items()
                if "lora_B" in k and "previous_lora_weights" not in k
            }
            log(
                f"  [TRACE-EVAL] New best eval_trace_score={trace_score:.4f} "
                f"(step={self.state.global_step})"
            )
        else:
            self._trace_eval_no_improve += 1
            log(
                f"  [TRACE-EVAL] eval_trace_score={trace_score:.4f} "
                f"(best={self._best_eval_rougeL:.4f}, "
                f"no_improve={self._trace_eval_no_improve})"
            )

        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics
        )
        if (
            self.trace_early_stopping_patience > 0
            and self._trace_eval_no_improve >= self.trace_early_stopping_patience
        ):
            self.control.should_training_stop = True
            log(
                "  [TRACE-EVAL] Early stopping triggered: "
                f"patience={self.trace_early_stopping_patience}, "
                f"best_eval_trace_score={self._best_eval_rougeL:.4f}"
            )
        return metrics

    def restore_best_model(self) -> float:
        if self._best_adapter_state is None and self._best_lora_A_state is None:
            log("  [TRACE-EVAL] No best checkpoint found. Using final model.")
            return self._best_eval_rougeL

        state = self._best_adapter_state
        if state is None:
            state = {}
            state.update(self._best_lora_A_state or {})
            state.update(self._best_lora_B_state or {})
        info = load_named_parameter_state(self.model, state, strict=False)
        restored = len(info["loaded"])
        log(
            f"  [TRACE-EVAL] Restored best model "
            f"(eval_trace_score={self._best_eval_rougeL:.4f}, {restored} tensors)"
        )
        return self._best_eval_rougeL


def evaluate_continual_trace_split(
    model,
    tokenizer,
    samples: list[dict],
    max_source_length: int,
    max_target_length: int,
    max_new_tokens: int,
    batch_size: int,
    seen_task_names: list[str],
    cur_round: int,
    prediction_dir: Path,
    postprocess: bool = True,
    skip_existing_predictions: bool = False,
    epoch: float | None = None,
    global_step: int | None = None,
    task_indices: dict[str, int] | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    task_scores: list[float] = []
    total_runtime = 0.0
    total_steps = 0
    total_samples = 0

    log(
        f"[PREDICT] Round {cur_round}: evaluating {len(seen_task_names)} "
        f"seen TRACE task(s); writing to {prediction_dir}"
    )

    samples_by_task: dict[str, list[dict]] = {task: [] for task in seen_task_names}
    for sample in samples:
        dataset_name = sample.get("Dataset")
        if dataset_name in samples_by_task:
            samples_by_task[dataset_name].append(sample)

    for task_idx, task_name in enumerate(seen_task_names):
        result_task_idx = task_indices.get(task_name, task_idx) if task_indices else task_idx
        task_samples = samples_by_task.get(task_name, [])
        if not task_samples:
            log(f"[PREDICT] {task_name}: no samples, skipping")
            continue

        pred_path = prediction_dir / f"results-{cur_round}-{result_task_idx}-{task_name}.json"
        if skip_existing_predictions and prediction_file_complete(pred_path):
            try:
                existing = evaluate_prediction_file(
                    pred_path,
                    postprocess=postprocess,
                    rewrite=True,
                )
                payload_score = float(existing["score"])
                payload_eval = existing["metrics"]
                payload = {
                    "score": payload_score,
                    "eval": payload_eval,
                    "labels": [],
                }
                try:
                    with pred_path.open("r", encoding="utf-8") as fin:
                        saved_payload = json.load(fin)
                    payload["labels"] = saved_payload.get("labels", [])
                except Exception:
                    payload["labels"] = []
                log(f"[PREDICT] {task_name}: reusing complete prediction file {pred_path}")
                gen_lens: list[int] = []
                runtime = 0.0
                steps = 0
                references = payload["labels"]
                score_pct = payload_score * 100.0
                task_scores.append(score_pct)
                main_metric_key = TRACE_TASK_METRICS.get(task_name, "rouge-L")
                log(
                    f"[PREDICT] {task_name}: {main_metric_key}="
                    f"{float(payload_eval[main_metric_key]):.4f}, "
                    f"TRACE score={score_pct:.4f}; reused {pred_path}"
                )
                metrics[f"predict_TRACE_score_for_{task_name}"] = round(score_pct, 4)
                metrics[f"predict_{main_metric_key}_for_{task_name}"] = round(
                    float(payload_eval[main_metric_key]), 4
                )
                for metric_name, value in payload_eval.items():
                    metrics[f"predict_TRACE_{metric_name}_for_{task_name}"] = round(float(value), 4)
                metrics[f"predict_gen_len_for_{task_name}"] = round(_mean(gen_lens), 4)
                metrics[f"predict_samples_for_{task_name}"] = len(references)
                total_runtime += runtime
                total_steps += steps
                total_samples += len(references)
                continue
            except Exception as exc:
                log(f"[PREDICT] {task_name}: existing file invalid ({exc}); regenerating")

        log(f"[PREDICT] {task_name}: generating {len(task_samples)} samples")
        predictions, references, gen_lens, runtime, steps = generate_predictions_cl(
            model,
            tokenizer,
            task_samples,
            max_source_length,
            max_target_length,
            max_new_tokens,
            batch_size,
            desc=f"TRACE predict {task_name}",
        )
        prompts = [render_prompt(sample) for sample in task_samples]
        payload = build_prediction_payload(
            task_name,
            prompts,
            predictions,
            references,
            postprocess=postprocess,
        )
        score_pct = float(payload["score"]) * 100.0
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        with pred_path.open("w", encoding="utf-8") as fout:
            json.dump(payload, fout, ensure_ascii=False, indent=2)

        task_scores.append(score_pct)
        main_metric_key = TRACE_TASK_METRICS.get(task_name, "rouge-L")
        log(
            f"[PREDICT] {task_name}: {main_metric_key}="
            f"{float(payload['eval'][main_metric_key]):.4f}, "
            f"TRACE score={score_pct:.4f}; saved {pred_path}"
        )
        metrics[f"predict_TRACE_score_for_{task_name}"] = round(score_pct, 4)
        metrics[f"predict_{main_metric_key}_for_{task_name}"] = round(
            float(payload["eval"][main_metric_key]), 4
        )
        for metric_name, value in payload["eval"].items():
            metrics[f"predict_TRACE_{metric_name}_for_{task_name}"] = round(float(value), 4)
        metrics[f"predict_gen_len_for_{task_name}"] = round(
            _mean(gen_lens),
            4,
        )
        metrics[f"predict_samples_for_{task_name}"] = len(references)

        total_runtime += float(runtime)
        total_steps += int(steps)
        total_samples += len(references)

    metrics["predict_trace_OP"] = round(_mean(task_scores), 4)
    metrics["predict_runtime"] = total_runtime
    metrics["predict_samples"] = total_samples
    metrics["predict_steps_per_second"] = round(total_steps / max(total_runtime, 1e-9), 3)
    metrics["predict_samples_per_second"] = round(total_samples / max(total_runtime, 1e-9), 3)
    if epoch is not None:
        metrics["epoch"] = float(epoch)
    if global_step is not None:
        metrics["predict_global_step"] = int(global_step)
    return metrics


def parse_task_order(order: str | None, task_order: str | None) -> list[str]:
    if task_order:
        return [task.strip() for task in task_order.split(",") if task.strip()]
    if order:
        return resolve_trace_order(order)
    raise ValueError("Pass either --task_order or --order")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TRACE Continual Learning (LLaMA GainLoRA + sepia/TIL router)"
    )

    parser.add_argument("--score_only", action="store_true")
    parser.add_argument("--prediction_dir", type=Path, default=None)
    parser.add_argument("--score_output", type=Path, default=None)
    parser.add_argument("--order", type=str, default="order1")
    parser.add_argument("--predict_only", action="store_true")
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument("--skip_existing_predictions", action="store_true")
    parser.add_argument("--skip_continual_predict_after_train", action="store_true")
    parser.add_argument("--eval_current_task_only_after_train", action="store_true")
    parser.add_argument(
        "--eval_split",
        type=str,
        default="test",
        choices=["dev", "test"],
        help="Which split to use for evaluation after training",
    )

    parser.add_argument("--model_name_or_path", type=str, default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--lora_r", type=int, default=4)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_target_layer_start", type=int, default=0)
    parser.add_argument("--lora_target_layer_end", type=int, default=-1)
    parser.add_argument("--train_lora_only", action="store_true", default=False)
    parser.add_argument("--tokenizer_use_fast", action="store_true", default=False)
    parser.add_argument("--tokenizer_truncation_side", choices=["left", "right"], default="left")

    parser.add_argument(
        "--data_dir",
        type=Path,
        # was CONTINUAL_DIR (two levels above the repo); the benchmark now lives in <repo>/data/
        default=ROOT_DIR / "data/TRACE-Benchmark" / "LLM-CL-Benchmark_Reasoning",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=ROOT_DIR / "outputs/logs_and_outputs" / "sepia_trace_llama_cl",
    )

    parser.add_argument("--cur_task_id", type=int, default=None)
    parser.add_argument("--task_order", type=str, default=None)
    parser.add_argument("--previous_lora_path", type=str, default=None)
    parser.add_argument("--srt_load_path", type=str, default=None)

    parser.add_argument("--use_srt_router", action="store_true", default=True)
    parser.add_argument("--no_srt_router", dest="use_srt_router", action="store_false")
    parser.add_argument("--router_type", type=str, default="tbdpen", choices=["tbdpen", "sepia"])
    # main.tex:229 fixes the component count to
    # K_t = min(K_max, max(floor(N_t/n_min), 1)); til_degradation forces K_c=1
    # and short-circuits that rule, so it cannot be the default. The paper
    # describes no such switch — it stays reachable only as an explicit ablation
    # (same default as entrypoints/run_sepia_llama_cl.py).
    parser.add_argument("--til_degradation", action="store_true", default=False,
                        help="Ablation: force K_c=1 instead of the paper's K_t rule (default: False)")
    parser.add_argument("--no_til_degradation", dest="til_degradation", action="store_false",
                        help="Allow multi-component T-BDPEN statistics instead of forcing K_c=1")
    parser.add_argument("--topology_k", type=int, default=4)
    parser.add_argument("--energy_hidden", type=int, default=128)
    parser.add_argument("--boundary_condition_max", type=float, default=1e6)
    parser.add_argument(
        "--srt_shrinkage",
        type=str,
        default=None,
        choices=["ss_diag", "ridge", "lw"],
        help="defaults to ss_diag for T-BDPEN and ridge for legacy SEPIA",
    )
    parser.add_argument(
        "--srt_profile",
        type=str,
        default="runtime_llama",
        choices=["runtime_llama", "legacy_ablation"],
    )
    parser.add_argument("--srt_max_emb_samples", type=int, default=2000)
    parser.add_argument("--srt_pca_components", type=int, default=None)
    parser.add_argument("--srt_skip_forward", action="store_true", default=False)
    # K_max, the component budget of main.tex:229's K_t rule. main.tex:890
    # reports the stored signature "with K=5 and r=8"; supplementary.tex:297
    # pins the same symbol as K_max=5 (used only to resolve the numeric value
    # main.tex leaves as a symbol). Default 3 under-ran the paper's budget.
    parser.add_argument("--srt_K_components", type=int, default=5,
                        help="K_max, the component budget per task signature (paper: 5)")
    parser.add_argument("--residual_lr", type=float, default=1e-3)
    parser.add_argument("--residual_epochs", type=int, default=5)
    parser.add_argument("--lambda_anchor", type=float, default=0.5)
    parser.add_argument("--eta_boundary", type=float, default=0.5)
    parser.add_argument("--n_confident", type=int, default=50)
    parser.add_argument("--n_boundary", type=int, default=100)

    parser.add_argument("--sgwi", action="store_true", default=True)
    parser.add_argument("--no_sgwi", dest="sgwi", action="store_false")
    parser.add_argument("--sgwi_forward_extract", action="store_true", default=False)

    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_source_length", type=int, default=1024)
    parser.add_argument("--max_target_length", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--trace_postprocess", action="store_true", default=True)
    parser.add_argument("--no_trace_postprocess", dest="trace_postprocess", action="store_false")

    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--num_train_epochs", type=float, default=5)
    parser.add_argument(
        "--eval_every_epochs",
        type=float,
        default=1.0,
        help="Run dev evaluation every N epochs. TRACE test prediction is still run separately.",
    )
    parser.add_argument(
        "--trace_early_stopping_patience",
        type=int,
        default=0,
        help="Stop training after this many dev evals without TRACE-score improvement. 0 disables it.",
    )
    parser.add_argument("--trace_early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument(
        "--trace_eval_start_epoch",
        type=float,
        default=0.0,
        help="Skip TRACE dev evaluation before this epoch. 0 evaluates from the first scheduled eval.",
    )
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument(
        "--no_gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
    )
    parser.add_argument(
        "--deepspeed",
        type=str,
        default=resolve_default_ds_config(),
    )
    parser.add_argument("--use_auth_token", action="store_true")
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=-1)

    parser.add_argument("--tbdpen_expert_opt", action="store_true")
    parser.add_argument("--tbdpen_expert_embedding_dir", type=Path, default=None)
    parser.add_argument(
        "--tbdpen_embedding_cache_origin",
        choices=["arrival_extract", "precomputed_trace"],
        default="arrival_extract",
        help=(
            "Audit-only provenance for the current-task embedding file. It does not "
            "relax the causal worker or cache-read checks."
        ),
    )
    parser.add_argument(
        "--causal_run_contract",
        type=str,
        default=None,
        help="SHA-256 fingerprint of the strict TRACE stream configuration; required for expert runs.",
    )
    parser.add_argument(
        "--tbdpen_expert_geometry_tasks",
        type=str,
        default=None,
        help="Must equal the causal task prefix through --cur_task_id; validated before training.",
    )
    parser.add_argument("--tbdpen_no_weighted_loss", dest="tbdpen_weighted_loss", action="store_false")
    parser.add_argument("--tbdpen_weighted_loss", dest="tbdpen_weighted_loss", action="store_true", default=True)
    parser.add_argument("--tbdpen_no_noise", dest="tbdpen_noise", action="store_false")
    parser.add_argument("--tbdpen_noise", dest="tbdpen_noise", action="store_true", default=True)
    parser.add_argument("--tbdpen_no_kl", dest="tbdpen_kl", action="store_false")
    parser.add_argument("--tbdpen_kl", dest="tbdpen_kl", action="store_true", default=True)
    parser.add_argument("--tbdpen_geo_sam", action="store_true")
    parser.add_argument("--tbdpen_no_lora_plus", dest="tbdpen_lora_plus", action="store_false")
    parser.add_argument("--tbdpen_lora_plus", dest="tbdpen_lora_plus", action="store_true", default=True)
    parser.add_argument("--tbdpen_rarity_gamma", type=float, default=0.6)
    parser.add_argument("--tbdpen_rarity_min", type=float, default=0.5)
    parser.add_argument("--tbdpen_rarity_max", type=float, default=3.0)
    parser.add_argument("--tbdpen_boundary_lambda", type=float, default=1.0)
    # Directed Reclaimability (§3.4.2) — opt-in expert-side teacher imitation.
    parser.add_argument("--tbdpen_dr", action="store_true", default=False,
                        help="Enable Directed Reclaimability on the LLaMA expert.")
    parser.add_argument("--tbdpen_dr_eta", type=float, default=0.5)
    parser.add_argument("--tbdpen_dr_tau_g", type=float, default=0.8)
    parser.add_argument("--tbdpen_dr_kappa_floor", type=float, default=0.0)
    # Reverse-KL direction is an ablation, not the method: the default is the
    # objective as written in main.tex Eq. (9)-(11).  `choices` makes a typo an
    # immediate argparse error instead of a run that silently trains the
    # published direction under an ablation run name.
    parser.add_argument("--tbdpen_dr_kl_direction", type=str,
                        choices=("teacher_student", "student_teacher"),
                        default="teacher_student")
    # "gated" is the self-normalized E-hat_B of the appendix, to which eta_DR is
    # calibrated; "batch" divides by B instead. Same reasoning as above for
    # `choices`: a typo must not silently pick the other normalization.
    parser.add_argument("--tbdpen_dr_kl_norm", type=str,
                        choices=("batch", "gated"), default="gated")
    parser.add_argument("--tbdpen_weight_min", type=float, default=0.5)
    parser.add_argument("--tbdpen_weight_max", type=float, default=3.0)
    parser.add_argument("--tbdpen_weight_strength", type=float, default=0.5)
    parser.add_argument("--tbdpen_normalize_weights",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tbdpen_alpha_min", type=float, default=0.0)
    parser.add_argument("--tbdpen_alpha_max", type=float, default=5.0)
    parser.add_argument("--tbdpen_noise_scope", choices=["source", "all"], default="source")
    parser.add_argument("--tbdpen_label_smoothing", type=float, default=0.05)
    parser.add_argument("--tbdpen_kl_beta", type=float, default=0.05)
    parser.add_argument("--tbdpen_sam_rho", type=float, default=0.03)
    parser.add_argument("--tbdpen_sam_boundary_lambda", type=float, default=1.0)
    parser.add_argument("--tbdpen_sam_max_tokens", type=int, default=256)
    parser.add_argument("--tbdpen_lora_plus_lr_a", type=float, default=1e-4)
    parser.add_argument("--tbdpen_lora_plus_lr_b", type=float, default=8e-4)
    args = parser.parse_args()
    if args.srt_shrinkage is None:
        args.srt_shrinkage = "ss_diag" if args.router_type == "tbdpen" else "ridge"
    elif args.router_type == "sepia" and args.srt_shrinkage == "ss_diag":
        parser.error(
            "--srt_shrinkage ss_diag is implemented only by T-BDPEN; "
            "use --srt_shrinkage ridge with --router_type sepia"
        )
    return args


def score_only(args: argparse.Namespace) -> None:
    if args.prediction_dir is None:
        raise ValueError("--score_only requires --prediction_dir")
    task_order = parse_task_order(args.order, args.task_order)
    log(f"[SCORE] Recomputing TRACE summary from {args.prediction_dir}")
    log(f"[SCORE] Task order: {task_order}")
    summary = summarize_prediction_dir(
        args.prediction_dir,
        task_order=task_order,
        postprocess=args.trace_postprocess,
        rewrite=True,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.score_output is not None:
        write_summary(args.score_output, summary)
        log(f"[SCORE] Wrote summary to {args.score_output}")


def configure_current_lora_target_layers(
    model: nn.Module,
    *,
    start: int,
    end: int,
) -> tuple[int, int]:
    """Enable current q/v LoRA only for decoder layers in [start, end)."""
    core = getattr(model, "model", None)
    layers = getattr(core, "layers", None)
    if layers is None:
        return 0, 0
    n_layers = len(layers)
    target_start = max(0, min(start, n_layers))
    target_end = n_layers if end < 0 else max(target_start, min(end, n_layers))
    active = 0
    inactive = 0
    for idx, layer in enumerate(layers):
        enabled = target_start <= idx < target_end
        attn = getattr(layer, "self_attn", None)
        for module_name in ("lora_q", "lora_v"):
            lora = getattr(attn, module_name, None) if attn is not None else None
            if lora is None:
                continue
            for param in lora.parameters():
                param.requires_grad = enabled
                if not enabled:
                    param.data.zero_()
            if enabled:
                active += 1
            else:
                inactive += 1
    return active, inactive


def _validate_causal_checkpoint_manifest(
    checkpoint_dir: Path,
    *,
    expected_prefix: tuple[str, ...],
    dr_enabled: bool,
    dr_eta: float,
    dr_tau_g: float,
    dr_kappa_floor: float,
    causal_run_contract: str,
) -> None:
    """Require strict causal provenance before using an old expert/router.

    The shell checks this during smart resume as well, but keeping the check in
    the worker prevents a direct invocation from mixing a legacy global-geometry
    checkpoint into an otherwise causal task stream.
    """
    manifest_path = checkpoint_dir / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"Causal checkpoint {checkpoint_dir} has no checkpoint_manifest.json"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"Cannot read causal checkpoint manifest {manifest_path}: {exc}"
        ) from exc
    if manifest.get("completed") is not True:
        raise ValueError(f"Causal checkpoint {checkpoint_dir} is not marked completed")

    protocol = manifest.get("causal_signature_protocol")
    if not isinstance(protocol, dict) or protocol.get("enabled") is not True:
        raise ValueError(
            f"Checkpoint {checkpoint_dir} was not produced by the strict causal protocol"
        )
    actual_prefix = tuple(str(task) for task in protocol.get("arrival_prefix", []))
    if actual_prefix != expected_prefix:
        raise ValueError(
            f"Causal checkpoint prefix mismatch at {checkpoint_dir}: expected "
            f"{expected_prefix!r}, found {actual_prefix!r}"
        )
    if protocol.get("old_embedding_cache_reads") is not False:
        raise ValueError(
            f"Checkpoint {checkpoint_dir} does not prove old embedding-cache reads were disabled"
        )
    if protocol.get("run_contract") != causal_run_contract:
        raise ValueError(
            f"Causal run-contract mismatch at {checkpoint_dir}; do not mix checkpoints "
            "from different model/data/router/training configurations."
        )
    cache_access = protocol.get("current_embedding_cache")
    if not isinstance(cache_access, dict):
        raise ValueError(
            f"Checkpoint {checkpoint_dir} lacks current embedding-cache provenance"
        )
    if cache_access.get("current_task_only") is not True:
        raise ValueError(
            f"Checkpoint {checkpoint_dir} does not prove current-task-only cache access"
        )
    if cache_access.get("future_cache_entries_read") is not False:
        raise ValueError(
            f"Checkpoint {checkpoint_dir} does not prove future cache entries were not read"
        )

    actual_dr = protocol.get("directed_reclaimability")
    if not isinstance(actual_dr, dict):
        raise ValueError(f"Checkpoint {checkpoint_dir} lacks directed-reclaimability provenance")
    if bool(actual_dr.get("enabled", False)) != bool(dr_enabled):
        raise ValueError(
            f"Directed-reclaimability setting mismatch at {checkpoint_dir}: expected "
            f"enabled={bool(dr_enabled)!r}, found {actual_dr.get('enabled')!r}"
        )
    for key, expected in (
        ("eta", dr_eta),
        ("tau_g", dr_tau_g),
        ("kappa_floor", dr_kappa_floor),
    ):
        try:
            actual = float(actual_dr[key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Checkpoint {checkpoint_dir} has no valid DR {key!r} value"
            ) from exc
        if not math.isclose(actual, float(expected), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"Directed-reclaimability {key} mismatch at {checkpoint_dir}: "
                f"expected {expected!r}, found {actual!r}"
            )


def validate_causal_tbdpen_protocol(
    args: argparse.Namespace,
    task_order: list[str],
) -> tuple[str, ...]:
    """Reject non-causal expert geometry before any model/data work begins.

    At task t, the prior router checkpoint supplies signatures for tasks < t and
    frozen LoRA checkpoints supply the possible teachers.  The current task is
    the only raw embedding cache consumed by expert-side geometry.  This turns
    the paper's information constraint into a fail-closed runtime invariant.
    """
    if args.tbdpen_dr and not args.tbdpen_expert_opt:
        raise ValueError("--tbdpen_dr requires --tbdpen_expert_opt")
    if not args.tbdpen_expert_opt:
        return ()
    if not args.use_srt_router or args.router_type != "tbdpen":
        raise ValueError(
            "--tbdpen_expert_opt requires --use_srt_router and --router_type tbdpen"
        )
    if args.tbdpen_expert_embedding_dir is None:
        raise ValueError("--tbdpen_expert_embedding_dir is required for causal expert geometry")
    if not args.causal_run_contract:
        raise ValueError(
            "--causal_run_contract is required for causal expert geometry; use the canonical shell runner"
        )
    if args.tbdpen_embedding_cache_origin == "precomputed_trace" and args.order.lower() not in {
        "order1", "orderl", "trace", "trace1", "tracer1", "canonical", "standard",
        "order2", "trace2", "tracer2",
    }:
        raise ValueError(
            "--tbdpen_embedding_cache_origin=precomputed_trace is valid only for TRACE order1/order2"
        )
    if args.cur_task_id != len(task_order) - 1:
        raise ValueError(
            "A causal expert worker must receive only the arrival prefix ending at "
            f"the current task. Received cur_task_id={args.cur_task_id} for "
            f"task_order={task_order!r}."
        )

    prefix = tuple(str(task) for task in task_order)
    supplied = tuple(
        task.strip()
        for task in (args.tbdpen_expert_geometry_tasks or "").split(",")
        if task.strip()
    )
    if supplied and supplied != prefix:
        raise ValueError(
            "Non-causal geometry list rejected: task "
            f"{args.cur_task_id} requires prefix {prefix!r}, received {supplied!r}."
        )
    args.tbdpen_expert_geometry_tasks = ",".join(prefix)

    if args.predict_only:
        return prefix

    prior_loras = [path.strip() for path in (args.previous_lora_path or "").split(",") if path.strip()]
    if args.cur_task_id == 0:
        if args.srt_load_path:
            raise ValueError("Task 0 must not load a prior router checkpoint in the causal protocol")
        if prior_loras:
            raise ValueError("Task 0 must not load prior LoRA checkpoints in the causal protocol")
    else:
        if not args.srt_load_path:
            raise ValueError(
                "Task t>0 requires --srt_load_path from task t-1 for causal expert geometry"
            )
        if not Path(args.srt_load_path).is_dir():
            raise FileNotFoundError(
                f"Causal router checkpoint does not exist: {args.srt_load_path}"
            )
        if len(prior_loras) != args.cur_task_id:
            raise ValueError(
                "Task t requires exactly t frozen prior LoRA checkpoints; expected "
                f"{args.cur_task_id}, received {len(prior_loras)}."
            )
        missing_loras = [path for path in prior_loras if not Path(path).is_dir()]
        if missing_loras:
            raise FileNotFoundError(
                f"Frozen prior LoRA checkpoint(s) do not exist: {missing_loras}"
            )
        _validate_causal_checkpoint_manifest(
            Path(args.srt_load_path),
            expected_prefix=prefix[:-1],
            dr_enabled=args.tbdpen_dr,
            dr_eta=args.tbdpen_dr_eta,
            dr_tau_g=args.tbdpen_dr_tau_g,
            dr_kappa_floor=args.tbdpen_dr_kappa_floor,
            causal_run_contract=args.causal_run_contract,
        )
        for old_idx, old_path in enumerate(prior_loras):
            _validate_causal_checkpoint_manifest(
                Path(old_path),
                expected_prefix=prefix[: old_idx + 1],
                dr_enabled=args.tbdpen_dr,
                dr_eta=args.tbdpen_dr_eta,
                dr_tau_g=args.tbdpen_dr_tau_g,
                dr_kappa_floor=args.tbdpen_dr_kappa_floor,
                causal_run_contract=args.causal_run_contract,
            )
    return prefix


def main() -> None:
    args = parse_args()
    if args.score_only:
        score_only(args)
        return
    args.deepspeed = resolve_deepspeed_config_path(args.deepspeed)

    task_order = parse_task_order(args.order, args.task_order)
    if args.cur_task_id is None:
        raise ValueError("--cur_task_id is required for training/evaluation")
    if args.cur_task_id < 0 or args.cur_task_id >= len(task_order):
        raise ValueError(f"--cur_task_id={args.cur_task_id} out of range for {len(task_order)} tasks")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    cur_task_id = args.cur_task_id
    cur_task = task_order[cur_task_id]
    causal_geometry_prefix = validate_causal_tbdpen_protocol(args, task_order)
    run_name = f"{cur_task_id}-{cur_task}"
    if args.predict_only:
        if args.checkpoint_dir is None:
            args.checkpoint_dir = args.output_dir / "saved_weights"
        if args.srt_load_path is None:
            args.srt_load_path = str(args.checkpoint_dir)

    log("=" * 60)
    log(f"[TRACE] Task {cur_task_id + 1}/{len(task_order)}: {cur_task}")
    log(f"[TRACE] Task order:         {task_order}")
    log(f"[TRACE] data_dir:           {args.data_dir}")
    log(f"[TRACE] output_dir:         {args.output_dir}")
    log(f"[TRACE] previous_lora_path: {args.previous_lora_path}")
    log(f"[TRACE] srt_load_path:      {args.srt_load_path}")
    if args.tbdpen_expert_opt:
        log(
            "[TRACE] causal geometry:    "
            f"{list(causal_geometry_prefix)} (old embedding-cache reads disabled, "
            f"current-cache origin={args.tbdpen_embedding_cache_origin})"
        )
    if args.predict_only:
        log(f"[TRACE] predict_only:       True")
        log(f"[TRACE] checkpoint_dir:    {args.checkpoint_dir}")
    log(f"[TRACE] router_type:        {args.router_type}")
    log(f"[TRACE] til_degradation:    {args.til_degradation}")
    log(f"[TRACE] sgwi:               {args.sgwi}")
    log(
        "[TRACE] train cfg: "
        f"lora_r={args.lora_r}, batch={args.per_device_train_batch_size}, "
        f"grad_accum={args.gradient_accumulation_steps}, epochs={args.num_train_epochs}, "
        f"lr={args.learning_rate}, scheduler={args.lr_scheduler_type}, seed={args.seed}"
    )
    log(
        "[TRACE] lengths: "
        f"source={args.max_source_length}, target={args.max_target_length}, "
        f"new_tokens={args.max_new_tokens}"
    )
    log(
        "[TRACE] LoRA/tokenizer config: "
        f"fast_tokenizer={args.tokenizer_use_fast}, "
        f"truncation_side={args.tokenizer_truncation_side}, "
        f"lora_layers=[{args.lora_target_layer_start}, {args.lora_target_layer_end if args.lora_target_layer_end >= 0 else 'end'}), "
        f"train_lora_only={args.train_lora_only}"
    )
    log("=" * 60)

    token = True if args.use_auth_token else None
    dtype = torch.bfloat16 if args.bf16 else torch.float32

    log(f"[LOAD] Loading tokenizer from {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        # llama3 wrapper sets SEPIA_TOKENIZER_USE_FAST=1 (LLaMA-3 = fast-only tiktoken);
        # otherwise fall back to the CLI default → LLaMA-2 runs unchanged.
        use_fast=(True if os.environ.get("SEPIA_TOKENIZER_USE_FAST") == "1" else args.tokenizer_use_fast),
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.bos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = args.tokenizer_truncation_side
    log(
        f"[LLAMA3-FIX] is_fast={tokenizer.is_fast}, "
        f"prepend_bos={os.environ.get('SEPIA_PREPEND_BOS') == '1'}, "
        f"use_gqa={os.environ.get('SEPIA_USE_GQA') == '1'}, "
        f"bos_id={tokenizer.bos_token_id}, eos_id={tokenizer.eos_token_id}"
    )

    log(f"[LOAD] Loading model config from {args.model_name_or_path}")
    config = AutoConfig.from_pretrained(args.model_name_or_path, token=token)
    config.pad_token_id = tokenizer.pad_token_id
    config.use_cache = False

    log(f"[DATA] Building TRACE splits for current task {cur_task}")
    train_samples, dev_samples, _ = build_trace_splits(
        data_dir=args.data_dir,
        task_name=cur_task,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )
    if args.tbdpen_expert_opt:
        for idx, sample in enumerate(train_samples):
            sample["_trace_index"] = idx
    log(f"[DATA] Current-task train/dev: {len(train_samples)}/{len(dev_samples)}")
    train_dataset = Dataset.from_list(train_samples)
    eval_dataset = Dataset.from_list(dev_samples)
    collator = CLCausalTaskCollator(
        tokenizer=tokenizer,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        srt_profile=args.srt_profile,
    )
    if args.tbdpen_expert_opt:
        collator = IndexedTraceCollator(collator)
        log("[SIGROUTE-EXPERT] Indexed collator enabled for geometry-controlled training")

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

    log(f"[LOAD] Loading base model and initializing current LoRA adapter")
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

    n_reinit = 0
    for module in model.modules():
        if (
            hasattr(module, "lora_A")
            and hasattr(module, "lora_B")
            and hasattr(module, "reset_parameters")
            and "previous_lora_weights" not in type(module).__module__
        ):
            module.reset_parameters()
            nn.init.zeros_(module.lora_B)
            n_reinit += 1
    log(f"[FIX] Re-initialized lora_A/B in {n_reinit} LoRA layers")

    if hasattr(model.model, "trans_input"):
        for layer in model.model.trans_input:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
    if hasattr(model.model, "prompt_key"):
        nn.init.uniform_(model.model.prompt_key.data, -1.0, 1.0)
        log("[FIX] Re-initialized prompt_key ~ U(-1,1)")

    if model.model.previous_prompts_keys is None and prev_lora_path:
        n_prev = len([p for p in prev_lora_path.split(",") if p.strip()])
        model.model.previous_prompts_keys = nn.Parameter(
            torch.zeros(n_prev, config.hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        log(f"[FIX] n_slots: dummy previous_prompts_keys shape=({n_prev}, {config.hidden_size})")

    del hf_base_model
    if prev_lora_path:
        log(f"[LOAD] Loading previous LoRA adapters from {prev_lora_path}")
        load_previous_lora(model, prev_lora_path, config)

    for name, param in model.named_parameters():
        param.requires_grad = False
        if (
            ("lora" in name and "previous_lora_weights" not in name)
            or (
                not args.train_lora_only
                and (
                    ("trans_input" in name and "previous_trans_input" not in name)
                    or "prompt_key" in name
                )
            )
        ):
            param.requires_grad = True

    active_lora, inactive_lora = configure_current_lora_target_layers(
        model,
        start=args.lora_target_layer_start,
        end=args.lora_target_layer_end,
    )
    log(
        "[MODEL] Current q/v LoRA target layers: "
        f"active_modules={active_lora}, inactive_zeroed_modules={inactive_lora}"
    )

    n_upcast = 0
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
            n_upcast += 1
    if n_upcast:
        log(f"[FIX] Upcast {n_upcast} trainable tensors to fp32")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"[MODEL] Trainable: {trainable / 1e6:.3f}M / {total / 1e6:.3f}M ({100 * trainable / total:.2f}%)")

    if not hasattr(model, "generation_config") or model.generation_config is None:
        model.generation_config = GenerationConfig.from_model_config(model.config)
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.bos_token_id = tokenizer.bos_token_id

    if args.predict_only:
        if args.checkpoint_dir is None:
            raise ValueError("--predict_only requires --checkpoint_dir or an output_dir/saved_weights checkpoint")
        if not checkpoint_complete(
            args.checkpoint_dir,
            args.router_type,
            require_router=args.use_srt_router and args.srt_load_path is None,
        ):
            raise FileNotFoundError(
                f"Checkpoint is incomplete: {args.checkpoint_dir}. "
                "Expected LoRA adapter files"
                + (
                    " plus sepia_router geometry/energy files."
                    if args.use_srt_router and args.srt_load_path is None
                    else "."
                )
            )
        info = load_minimal_adapter_checkpoint(model, args.checkpoint_dir)
        log(
            f"[RESUME] Loaded current adapter from {args.checkpoint_dir} "
            f"({info.get('format')}, tensors={len(info.get('loaded', []))})"
        )

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    step_per_epoch = math.ceil(
        len(train_dataset)
        / (args.per_device_train_batch_size * world_size * args.gradient_accumulation_steps)
    )
    eval_steps = max(1, math.ceil(args.eval_every_epochs * step_per_epoch))
    log(
        f"[TRAIN] step_per_epoch={step_per_epoch}, "
        f"eval_every_epochs={args.eval_every_epochs}, eval_steps={eval_steps}"
    )

    training_args = make_training_arguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        weight_decay=args.weight_decay,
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

    trainer_cls = TraceSRTSGWITrainer
    tbdpen_expert_config = None
    if args.tbdpen_expert_opt:
        class TraceTBDPENExpertTrainer(TBDPENGuidedExpertMixin, TraceSRTSGWITrainer):
            pass

        trainer_cls = TraceTBDPENExpertTrainer
        tbdpen_expert_config = TBDPENExpertConfig(
            enabled=True,
            embedding_dir=args.tbdpen_expert_embedding_dir,
            embedding_cache_origin=args.tbdpen_embedding_cache_origin,
            task_name=cur_task,
            geometry_tasks=causal_geometry_prefix,
            arrival_prefix=causal_geometry_prefix,
            use_weighted_loss=args.tbdpen_weighted_loss,
            use_noise=args.tbdpen_noise,
            use_kl=args.tbdpen_kl,
            use_sam=args.tbdpen_geo_sam,
            use_lora_plus=args.tbdpen_lora_plus,
            rarity_gamma=args.tbdpen_rarity_gamma,
            rarity_min=args.tbdpen_rarity_min,
            rarity_max=args.tbdpen_rarity_max,
            boundary_lambda=args.tbdpen_boundary_lambda,
            weight_min=args.tbdpen_weight_min,
            weight_max=args.tbdpen_weight_max,
            weight_strength=args.tbdpen_weight_strength,
            normalize_weights=args.tbdpen_normalize_weights,
            alpha_min=args.tbdpen_alpha_min,
            alpha_max=args.tbdpen_alpha_max,
            noise_scope=args.tbdpen_noise_scope,
            label_smoothing=args.tbdpen_label_smoothing,
            kl_beta=args.tbdpen_kl_beta,
            rho=args.tbdpen_sam_rho,
            rho_boundary_lambda=args.tbdpen_sam_boundary_lambda,
            sam_max_tokens=args.tbdpen_sam_max_tokens,
            lora_plus_lr_a=args.tbdpen_lora_plus_lr_a,
            lora_plus_lr_b=args.tbdpen_lora_plus_lr_b,
            dr_enabled=args.tbdpen_dr,
            dr_eta=args.tbdpen_dr_eta,
            dr_tau_g=args.tbdpen_dr_tau_g,
            dr_kappa_floor=args.tbdpen_dr_kappa_floor,
            dr_kl_direction=args.tbdpen_dr_kl_direction,
            dr_kl_norm=args.tbdpen_dr_kl_norm,
            dr_task_order=tuple(
                t.strip() for t in str(args.task_order).split(",") if t.strip()
            ),
            dr_cur_task_id=int(args.cur_task_id),
        )
        log(
            "[SIGROUTE-EXPERT] Trainer enabled: "
            f"embedding_dir={args.tbdpen_expert_embedding_dir}, "
            f"sam={args.tbdpen_geo_sam}, lora_plus={args.tbdpen_lora_plus}"
        )

    trainer_kwargs = dict(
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
        srt_pca_components=args.srt_pca_components,
        srt_profile=args.srt_profile,
        router_type=args.router_type,
        til_degradation=args.til_degradation,
        topology_k=args.topology_k,
        boundary_condition_max=args.boundary_condition_max,
        energy_hidden=args.energy_hidden,
        srt_K_components=args.srt_K_components,
        residual_lr=args.residual_lr,
        residual_epochs=args.residual_epochs,
        lambda_anchor=args.lambda_anchor,
        eta_boundary=args.eta_boundary,
        n_confident=args.n_confident,
        n_boundary=args.n_boundary,
        dev_samples=dev_samples,
        tokenizer=tokenizer,
        max_source_length=args.max_source_length,
        max_new_tokens=args.max_new_tokens,
        eval_batch_size=args.per_device_eval_batch_size,
        trace_task_name=cur_task,
        trace_postprocess=args.trace_postprocess,
        trace_early_stopping_patience=args.trace_early_stopping_patience,
        trace_early_stopping_min_delta=args.trace_early_stopping_min_delta,
        trace_eval_start_epoch=args.trace_eval_start_epoch,
    )
    if tbdpen_expert_config is not None:
        trainer_kwargs["tbdpen_expert_config"] = tbdpen_expert_config
    trainer = trainer_cls(**trainer_kwargs)

    if args.predict_only:
        log("[RESUME] Running predict-only from saved adapter/router checkpoint")
        eval_task_pos = task_order.index(cur_task)
        if args.eval_current_task_only_after_train:
            seen_task_names = [cur_task]
            task_indices = {cur_task: cur_task_id}
        else:
            seen_task_names = task_order[: eval_task_pos + 1]
            task_indices = None
        prediction_dir = args.prediction_dir or (args.output_dir.parent.parent / "predictions")
        missing_prediction_tasks: list[str] = []
        for task_idx, task_name in enumerate(seen_task_names):
            result_task_idx = task_indices.get(task_name, task_idx) if task_indices else task_idx
            pred_path = prediction_dir / f"results-{cur_task_id}-{result_task_idx}-{task_name}.json"
            if not (args.skip_existing_predictions and prediction_file_complete(pred_path)):
                missing_prediction_tasks.append(task_name)

        if torch.cuda.is_available():
            target_rank = args.local_rank if args.local_rank is not None and args.local_rank >= 0 else 0
            target_device = torch.device(f"cuda:{target_rank}")
            model.to(target_device)
            log(f"[RESUME] Predict-only model moved to {target_device}")
        else:
            log("[RESUME] Predict-only running on CPU because CUDA is unavailable")

        router_needed = args.use_srt_router
        if args.skip_existing_predictions and missing_prediction_tasks == [cur_task]:
            router_needed = False
            core = getattr(model, "model", None)
            if core is not None:
                core.use_srt_routing = False
            log(
                "[RESUME] Only the current task prediction is missing; "
                "using current adapter slot directly and skipping frozen-router attach"
            )

        if router_needed:
            if trainer.srt_router is None or len(getattr(trainer.srt_router, "signatures", {})) == 0:
                trainer.load_srt_signatures(str(args.checkpoint_dir), wire_model=True)
            log("[SIGROUTE-SIGNATURE] Attaching frozen extractor for predict-only routing")
            attach_frozen_extractor(
                model,
                args.model_name_or_path,
                token=token,
                dtype=dtype,
            )
        elif args.use_srt_router:
            log("[SIGROUTE-SIGNATURE] Predict-only router attach skipped for current-task-only resume")

        model.config.use_cache = True
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = True
        continual_samples = build_continual_trace_eval_samples(
            args.data_dir, seen_task_names, split=args.eval_split
        )
        continual_metrics = evaluate_continual_trace_split(
            model,
            tokenizer,
            continual_samples,
            args.max_source_length,
            args.max_target_length,
            args.max_new_tokens,
            args.per_device_eval_batch_size,
            seen_task_names,
            cur_round=cur_task_id,
            prediction_dir=prediction_dir,
            postprocess=args.trace_postprocess,
            skip_existing_predictions=args.skip_existing_predictions,
            epoch=0.0,
            global_step=0,
            task_indices=task_indices,
        )

        all_results_path = args.output_dir / "all_results.json"
        with all_results_path.open("w", encoding="utf-8") as fout:
            json.dump(dict(continual_metrics), fout, indent=2)

        outputs_dir = args.output_dir.parent
        with (outputs_dir / "task_order.txt").open("w", encoding="utf-8") as fout:
            fout.write(",".join(task_order))
        with (outputs_dir.parent / "trace_task_order.json").open("w", encoding="utf-8") as fout:
            json.dump({"tasks": task_order}, fout, indent=2)

        try:
            summary = summarize_prediction_dir(
                prediction_dir,
                task_order=task_order,
                postprocess=args.trace_postprocess,
                rewrite=True,
            )
            write_summary(outputs_dir.parent / "trace_summary.json", summary)
            log(f"[TRACE] Summary OP={summary['OP']:.4f}, BWT={summary['BWT']:.4f}")
        except Exception as exc:
            log(f"[TRACE] Summary skipped: {exc}")
        log("[RESUME] Predict-only complete")
        return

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
        log(
            "[SIGROUTE-WARMINIT] No pre-training frozen extractor loaded by default. "
            "Use --sgwi_forward_extract to enable forward extraction, or --srt_skip_forward with cache."
        )
    log("[SIGROUTE-SIGNATURE] Building regularization/router matrices")
    trainer.get_reg_matrix()
    log("[SIGROUTE-SIGNATURE] Regularization/router setup complete")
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
        log(f"[SIGROUTE-SIGNATURE] Fitting signature for '{cur_task}' before expert "
            f"training (main.tex:458-461)")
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
            log("[SIGROUTE-SIGNATURE] WARNING: no pre-training embeddings; "
                "falling back to the post-training fit inside on_task_end()")

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()

    log("[TRAIN] Starting trainer.train()")
    train_result = trainer.train()
    log("[TRAIN] trainer.train() finished")
    train_metrics = train_result.metrics
    train_metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", train_metrics)

    best_score = trainer.restore_best_model()
    log(f"[TRACE-EVAL] best current-task dev score: {best_score:.4f}")

    save_path = args.output_dir / "saved_weights"
    manifest = {
        "format": "trace_minimal_adapter_router",
        "version": 1,
        "task_id": cur_task_id,
        "task_name": cur_task,
        "task_order": task_order,
        "previous_lora_path": args.previous_lora_path,
        "router_type": args.router_type,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_layer_start": args.lora_target_layer_start,
        "lora_target_layer_end": args.lora_target_layer_end,
        "train_lora_only": args.train_lora_only,
        "tokenizer_use_fast": args.tokenizer_use_fast,
        "tokenizer_truncation_side": args.tokenizer_truncation_side,
        "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length,
        "max_new_tokens": args.max_new_tokens,
        "causal_signature_protocol": {
            "enabled": bool(args.tbdpen_expert_opt),
            "arrival_prefix": list(causal_geometry_prefix),
            "old_embedding_cache_reads": False,
            "run_contract": args.causal_run_contract,
            "current_embedding_cache": {
                "origin": args.tbdpen_embedding_cache_origin,
                "current_task_only": True,
                "future_cache_entries_read": False,
            },
            "directed_reclaimability": {
                "enabled": bool(args.tbdpen_dr),
                "eta": args.tbdpen_dr_eta,
                "tau_g": args.tbdpen_dr_tau_g,
                "kappa_floor": args.tbdpen_dr_kappa_floor,
            },
        },
        "best_eval_trace_score": best_score,
        "completed": False,
    }
    save_minimal_adapter_checkpoint(model, save_path, manifest)
    log(f"[SAVE] Minimal adapter checkpoint -> {save_path}")

    if args.use_srt_router:
        log("[SIGROUTE-SIGNATURE] Attaching frozen extractor for task-end signatures")
        attach_frozen_extractor(
            model,
            args.model_name_or_path,
            token=token,
            dtype=dtype,
        )
        trainer.on_task_end(cur_task)
        trainer.save_srt_signatures(str(save_path))
        manifest["router_saved"] = True
        log(f"[SAVE] Router geometry/energy checkpoint -> {save_path / 'sepia_router'}")
    else:
        stale_router = save_path / "sepia_router"
        if stale_router.exists():
            shutil.rmtree(stale_router)
            log(f"[SAVE] Removed stale signature-router artifact from no-router checkpoint: {stale_router}")
        manifest["router_saved"] = False
        log("[SAVE] Signature router disabled; adapter checkpoint saved without sepia_router artifact")
    manifest["completed"] = True
    write_manifest(save_path, manifest)

    if args.skip_continual_predict_after_train:
        log("[PREDICT] Skipping continual TRACE prediction after train")
        return

    model.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = True
    log("[PREDICT] Starting continual TRACE prediction")
    eval_task_pos = task_order.index(cur_task)
    if args.eval_current_task_only_after_train:
        seen_task_names = [cur_task]
        task_indices = {cur_task: cur_task_id}
        core = getattr(model, "model", None)
        if core is not None:
            core.use_srt_routing = False
        detach_frozen_extractor(model)
        log("[PREDICT] Current-task-only test evaluation; signature routing disabled")
    else:
        seen_task_names = task_order[: eval_task_pos + 1]
        task_indices = None
    continual_samples = build_continual_trace_eval_samples(
        args.data_dir, seen_task_names, split=args.eval_split
    )
    prediction_dir = args.prediction_dir or (args.output_dir.parent.parent / "predictions")

    continual_metrics = evaluate_continual_trace_split(
        model,
        tokenizer,
        continual_samples,
        args.max_source_length,
        args.max_target_length,
        args.max_new_tokens,
        args.per_device_eval_batch_size,
        seen_task_names,
        cur_round=cur_task_id,
        prediction_dir=prediction_dir,
        postprocess=args.trace_postprocess,
        skip_existing_predictions=args.skip_existing_predictions,
        epoch=float(getattr(trainer.state, "epoch", 0.0) or 0.0),
        global_step=int(getattr(trainer.state, "global_step", 0) or 0),
        task_indices=task_indices,
    )

    trainer.log(continual_metrics)
    trainer.log_metrics("predict", continual_metrics)

    all_results_path = args.output_dir / "all_results.json"
    all_results = dict(continual_metrics)
    if train_metrics:
        for key, value in train_metrics.items():
            if key.startswith("train_") or key == "total_flos":
                all_results[key] = value
    with all_results_path.open("w", encoding="utf-8") as fout:
        json.dump(all_results, fout, indent=2)

    outputs_dir = args.output_dir.parent
    with (outputs_dir / "task_order.txt").open("w", encoding="utf-8") as fout:
        fout.write(",".join(task_order))
    with (outputs_dir.parent / "trace_task_order.json").open("w", encoding="utf-8") as fout:
        json.dump({"tasks": task_order}, fout, indent=2)

    try:
        summary = summarize_prediction_dir(
            prediction_dir,
            task_order=task_order,
            postprocess=args.trace_postprocess,
            rewrite=True,
        )
        write_summary(outputs_dir.parent / "trace_summary.json", summary)
        log(f"[TRACE] Summary OP={summary['OP']:.4f}, BWT={summary['BWT']:.4f}")
    except Exception as exc:
        log(f"[TRACE] Summary skipped: {exc}")


if __name__ == "__main__":
    main()
