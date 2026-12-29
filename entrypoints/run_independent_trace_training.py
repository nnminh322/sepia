#!/usr/bin/env python3
"""Run independent single-task TRACE training through the existing SEPIA runner.

This is intentionally a thin launcher.  It does not reimplement model loading,
data loading, training, evaluation, checkpointing, or TRACE metrics.  For each
requested task it calls ``run_sepia_trace_llama_cl.py`` with a one-task
``--task_order`` and ``--cur_task_id 0``.

It is valid for an oracle single-task baseline only.  It cannot run the
signature-only geometry loss or Directed Reclaimability from the paper because
those mechanisms require the causal prefix router state and frozen old experts.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse


THIS_DIR = Path(__file__).resolve().parent
TIL_DIR = THIS_DIR.parent
SRC_DIR = TIL_DIR / "src"
for path in (TIL_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

_ARGV = sys.argv[:]
try:
    # run_sepia_trace_llama_cl.py has a lightweight import path when --help is
    # present.  Use it here because this launcher only needs order resolution
    # and the default DeepSpeed config path; the real training process imports
    # the full runner in its own subprocess.
    sys.argv = [sys.argv[0], "--help"]
    from run_sepia_trace_llama_cl import parse_task_order, resolve_default_ds_config  # noqa: E402
    from src.sigroute.evaluation.checkpointing import checkpoint_complete, prediction_file_complete  # noqa: E402
finally:
    sys.argv = _ARGV


LLAMA2_CONTEXT_LENGTH = 4096
DEFAULT_MAX_TARGET_LENGTH = 512
DEFAULT_MAX_SOURCE_LENGTH = LLAMA2_CONTEXT_LENGTH - DEFAULT_MAX_TARGET_LENGTH
DEFAULT_MAX_NEW_TOKENS = DEFAULT_MAX_TARGET_LENGTH


def parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_requested_tasks(args: argparse.Namespace) -> list[str]:
    full_order = parse_task_order(args.order, args.task_order)

    requested: list[str] = []
    has_named_or_id_request = bool(args.task) or bool(args.task_id)
    if not has_named_or_id_request:
        requested.extend(parse_csv(args.tasks))
    if args.task:
        requested.append(args.task)
    for task_id in args.task_id:
        if task_id < 0 or task_id >= len(full_order):
            raise ValueError(f"--task_id {task_id} out of range for {len(full_order)} tasks")
        requested.append(full_order[task_id])

    if not requested or any(item.lower() == "all" for item in requested):
        return full_order

    unknown = [task for task in requested if task not in full_order]
    if unknown:
        raise ValueError(f"Unknown task(s): {unknown}. Valid tasks: {full_order}")

    deduped: list[str] = []
    for task in requested:
        if task not in deduped:
            deduped.append(task)
    return deduped


def add_arg(cmd: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def add_flag(cmd: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        cmd.append(flag)


def build_task_command(
    *,
    args: argparse.Namespace,
    task_name: str,
    task_pos: int,
    extra_args: list[str],
) -> tuple[list[str], Path]:
    # Per-task SigRoute geometry is valid for SuperNI/Long (geometry is per-expert
    # and needs no causal prefix). Only TRACE requires the causal prefix state, so
    # block --tbdpen_expert_opt for TRACE runs only.
    _is_trace_run = "trace-benchmark" in str(args.data_dir).lower()
    _allow_legacy = os.environ.get("ALLOW_LEGACY_INDEPENDENT_TRACE") == "1"
    if _is_trace_run and args.tbdpen_expert_opt and not _allow_legacy:
        raise ValueError(
            "Independent task launches cannot use SigRoute expert geometry or DR. "
            "Use run_sepia_trace_llama_cl.sh, which carries the causal prefix state."
        )
    output_dir = args.output_dir / "outputs" / task_name
    checkpoint_dir = output_dir / "saved_weights"
    script = TIL_DIR / "entrypoints" / "run_sepia_trace_llama_cl.py"

    if args.launcher == "deepspeed":
        cmd = [
            args.deepspeed_bin,
            f"--num_gpus={args.num_gpus}",
            "--master_port",
            str(args.master_port + task_pos),
            str(script),
        ]
    else:
        cmd = [args.python_bin, str(script)]

    if args.mode == "eval_only":
        cmd.append("--predict_only")
        add_arg(cmd, "--checkpoint_dir", checkpoint_dir)
        if args.skip_existing_predictions:
            cmd.append("--skip_existing_predictions")

    cmd.extend(
        [
            "--order",
            args.order,
            "--task_order",
            task_name,
            "--cur_task_id",
            "0",
            "--model_name_or_path",
            args.model_name_or_path,
            "--data_dir",
            str(args.data_dir),
            "--output_dir",
            str(output_dir),
            "--no_sgwi",
            "--no_srt_router",
            "--srt_skip_forward",
            "--bf16",
            "--deepspeed",
            str(args.deepspeed),
            "--logging_steps",
            str(args.logging_steps),
            "--seed",
            str(args.seed + task_pos if args.increment_seed else args.seed),
        ]
    )

    add_arg(cmd, "--lora_r", args.lora_r)
    add_arg(cmd, "--lora_alpha", args.lora_alpha)
    add_arg(cmd, "--lora_dropout", args.lora_dropout)
    add_arg(cmd, "--lora_target_layer_start", args.lora_target_layer_start)
    add_arg(cmd, "--lora_target_layer_end", args.lora_target_layer_end)
    add_flag(cmd, "--train_lora_only", args.train_lora_only)
    add_flag(cmd, "--tokenizer_use_fast", args.tokenizer_use_fast)
    add_arg(cmd, "--tokenizer_truncation_side", args.tokenizer_truncation_side)
    train_batch_size = args.per_device_train_batch_size_by_task.get(
        task_name,
        args.per_device_train_batch_size,
    )
    eval_batch_size = args.per_device_eval_batch_size_by_task.get(
        task_name,
        args.per_device_eval_batch_size,
    )
    grad_accum_steps = args.gradient_accumulation_steps_by_task.get(
        task_name,
        args.gradient_accumulation_steps,
    )
    add_arg(cmd, "--per_device_train_batch_size", train_batch_size)
    add_arg(cmd, "--per_device_eval_batch_size", eval_batch_size)
    add_arg(
        cmd,
        "--gradient_accumulation_steps",
        grad_accum_steps,
    )
    add_arg(cmd, "--learning_rate", args.learning_rate)
    add_arg(cmd, "--weight_decay", args.weight_decay)
    add_arg(cmd, "--lr_scheduler_type", args.lr_scheduler_type)
    add_arg(cmd, "--num_train_epochs", args.epochs_by_task.get(task_name, args.num_train_epochs))
    add_arg(cmd, "--eval_every_epochs", args.eval_every_epochs)
    add_arg(cmd, "--trace_early_stopping_patience", args.trace_early_stopping_patience)
    add_arg(cmd, "--trace_early_stopping_min_delta", args.trace_early_stopping_min_delta)
    add_arg(cmd, "--trace_eval_start_epoch", args.trace_eval_start_epoch)
    add_arg(cmd, "--warmup_steps", args.warmup_steps)
    add_arg(cmd, "--max_source_length", args.max_source_length)
    add_arg(cmd, "--max_target_length", args.max_target_length)
    add_arg(cmd, "--max_new_tokens", args.max_new_tokens)
    add_arg(cmd, "--max_train_samples", args.max_train_samples)
    add_arg(cmd, "--max_eval_samples", args.max_eval_samples)

    # Router args are forwarded even though --no_srt_router makes them irrelevant
    # for independent training.  Keeping them explicit makes checkpoints and logs
    # easy to compare with the continual runner.
    add_arg(cmd, "--router_type", args.router_type)
    add_arg(cmd, "--srt_profile", args.srt_profile)
    add_arg(cmd, "--srt_shrinkage", args.srt_shrinkage)
    add_arg(cmd, "--srt_max_emb_samples", args.srt_max_emb_samples)
    add_arg(cmd, "--srt_K_components", args.srt_K_components)
    if args.til_degradation:
        cmd.append("--til_degradation")
    else:
        cmd.append("--no_til_degradation")
    add_arg(cmd, "--topology_k", args.topology_k)
    add_arg(cmd, "--energy_hidden", args.energy_hidden)
    add_arg(cmd, "--residual_lr", args.residual_lr)
    add_arg(cmd, "--residual_epochs", args.residual_epochs)
    add_arg(cmd, "--lambda_anchor", args.lambda_anchor)
    add_arg(cmd, "--eta_boundary", args.eta_boundary)
    add_arg(cmd, "--n_confident", args.n_confident)
    add_arg(cmd, "--n_boundary", args.n_boundary)

    add_flag(cmd, "--gradient_checkpointing", args.gradient_checkpointing)
    add_flag(cmd, "--use_auth_token", args.use_auth_token)

    cmd.extend(extra_args)
    return cmd, output_dir


def parse_epochs_by_task(value: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not value:
        return out
    for item in parse_csv(value):
        if "=" not in item:
            raise ValueError("--epochs_by_task entries must look like Task=12")
        task, epochs = item.split("=", 1)
        out[task.strip()] = float(epochs)
    return out


def parse_int_by_task(value: str | None, option_name: str) -> dict[str, int]:
    out: dict[str, int] = {}
    if not value:
        return out
    for item in parse_csv(value):
        if "=" not in item:
            raise ValueError(f"{option_name} entries must look like Task=8")
        task, raw_value = item.split("=", 1)
        out[task.strip()] = int(raw_value)
    return out


def write_independent_summary(output_dir: Path, tasks: list[str]) -> None:
    prediction_dir = output_dir / "predictions"
    rows = []
    for task in tasks:
        pred_path = prediction_dir / f"results-0-0-{task}.json"
        if not pred_path.exists():
            rows.append({"task": task, "complete": False, "path": str(pred_path)})
            continue
        with pred_path.open("r", encoding="utf-8") as fin:
            payload = json.load(fin)
        score = payload.get("score")
        rows.append(
            {
                "task": task,
                "complete": isinstance(score, (int, float)),
                "score": float(score) * 100.0 if isinstance(score, (int, float)) else None,
                "metrics": payload.get("eval", {}),
                "path": str(pred_path),
            }
        )

    complete_scores = [row["score"] for row in rows if row.get("complete")]
    summary = {
        "tasks": tasks,
        "completed": len(complete_scores) == len(tasks),
        "OP": sum(complete_scores) / len(complete_scores) if complete_scores else 0.0,
        "completed_count": len(complete_scores),
        "expected_count": len(tasks),
        "scores": rows,
    }
    summary_path = output_dir / "independent_summary.json"
    with summary_path.open("w", encoding="utf-8") as fout:
        json.dump(summary, fout, ensure_ascii=False, indent=2)
    print(
        f"[INDEPENDENT] summary OP={summary['OP']:.4f} "
        f"({summary['completed_count']}/{summary['expected_count']}) -> {summary_path}",
        flush=True,
    )


def validate_model_name_or_path(value: str) -> None:
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc.endswith("kaggle.com"):
        raise ValueError(
            "--model_name_or_path/--model must be a local model directory or a Hugging Face "
            "repo id, not a Kaggle dataset web URL. Attach the Kaggle dataset to the notebook "
            "and pass its mounted path, for example "
            "/kaggle/input/datasets/natmin322/llama-2-7b-hf-weights."
        )


def resolve_deepspeed_config_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.exists():
        return path.resolve()

    local_fallback = TIL_DIR / "configs" / "ds_configs" / path.name
    if local_fallback.exists():
        print(
            f"[WARN] DeepSpeed config not found: {path}. "
            f"Using local fallback: {local_fallback}",
            flush=True,
        )
        return local_fallback.resolve()

    default_path = Path(resolve_default_ds_config()).expanduser()
    if default_path.exists():
        print(
            f"[WARN] DeepSpeed config not found: {path}. "
            f"Using default: {default_path}",
            flush=True,
        )
        return default_path.resolve()

    raise FileNotFoundError(
        f"DeepSpeed config not found: {path}. "
        f"Also missing local fallback: {local_fallback}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independent TRACE task training by calling the existing SEPIA TRACE runner."
    )
    parser.add_argument("--model_name_or_path", "--model", required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--embedding_dir", type=Path, default=None)
    parser.add_argument("--order", default="order1")
    parser.add_argument("--task_order", default=None)
    parser.add_argument("--tasks", default="all", help="Comma-separated task names, or all.")
    parser.add_argument("--task", default=None, help="Train/eval exactly one named task.")
    parser.add_argument("--task_id", type=int, action="append", default=[], help="0-based id in --order.")
    parser.add_argument("--mode", choices=["train_eval", "eval_only"], default="train_eval")
    parser.add_argument("--launcher", choices=["deepspeed", "direct"], default="deepspeed")
    parser.add_argument("--deepspeed_bin", default="deepspeed")
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--master_port", type=int, default=29650)
    parser.add_argument("--deepspeed", default=resolve_default_ds_config())
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_existing_predictions", action="store_true")
    parser.add_argument("--smart_resume", action="store_true", default=True)
    parser.add_argument("--no_smart_resume", dest="smart_resume", action="store_false")

    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_layer_start", type=int, default=0)
    parser.add_argument("--lora_target_layer_end", type=int, default=-1)
    parser.add_argument("--train_lora_only", action="store_true", default=False)
    parser.add_argument("--tokenizer_use_fast", action="store_true", default=False)
    parser.add_argument("--tokenizer_truncation_side", choices=["left", "right"], default="left")
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument(
        "--per_device_train_batch_size_by_task",
        default=None,
        help="Comma-separated micro-batch overrides, e.g. MeetingBank=4,Py150=4",
    )
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument(
        "--per_device_eval_batch_size_by_task",
        default=None,
        help="Comma-separated eval batch overrides, e.g. MeetingBank=8,Py150=8",
    )
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument(
        "--gradient_accumulation_steps_by_task",
        default=None,
        help="Comma-separated overrides, e.g. C-STANCE=8,MeetingBank=4",
    )
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--num_train_epochs", type=float, default=15.0)
    parser.add_argument("--eval_every_epochs", type=float, default=1.0)
    parser.add_argument("--trace_early_stopping_patience", type=int, default=0)
    parser.add_argument("--trace_early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument("--trace_eval_start_epoch", type=float, default=0.0)
    parser.add_argument(
        "--epochs_by_task",
        default=None,
        help="Comma-separated overrides, e.g. C-STANCE=16,Py150=14,20Minuten=10",
    )
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--increment_seed", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")

    parser.add_argument("--max_source_length", type=int, default=DEFAULT_MAX_SOURCE_LENGTH)
    parser.add_argument("--max_target_length", type=int, default=DEFAULT_MAX_TARGET_LENGTH)
    parser.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)

    parser.add_argument("--router_type", default="tbdpen", choices=["tbdpen", "sepia"])
    parser.add_argument("--srt_profile", default="runtime_llama", choices=["runtime_llama", "legacy_ablation"])
    parser.add_argument(
        "--srt_shrinkage",
        default=None,
        choices=["ss_diag", "ridge", "lw"],
        help="defaults to ss_diag for T-BDPEN and ridge for legacy SEPIA",
    )
    parser.add_argument("--til_degradation", action="store_true", default=True)
    parser.add_argument("--no_til_degradation", dest="til_degradation", action="store_false")
    parser.add_argument("--srt_max_emb_samples", type=int, default=1)
    parser.add_argument("--srt_K_components", type=int, default=1)
    parser.add_argument("--topology_k", type=int, default=1)
    parser.add_argument("--energy_hidden", type=int, default=128)
    parser.add_argument("--residual_lr", type=float, default=1e-4)
    parser.add_argument("--residual_epochs", type=int, default=1)
    parser.add_argument("--lambda_anchor", type=float, default=0.5)
    parser.add_argument("--eta_boundary", type=float, default=0.0)
    parser.add_argument("--n_confident", type=int, default=1)
    parser.add_argument("--n_boundary", type=int, default=1)

    parser.add_argument("--tbdpen_expert_opt", "--expert_opt", action="store_true")
    parser.add_argument(
        "--tbdpen_expert_geometry_tasks",
        default=None,
        help="Comma-separated task names used to build T-BDPEN expert-training topology.",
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
    parser.add_argument("--tbdpen_rarity_gamma", type=float, default=0.5)
    parser.add_argument("--tbdpen_rarity_min", type=float, default=0.5)
    parser.add_argument("--tbdpen_rarity_max", type=float, default=3.0)
    parser.add_argument("--tbdpen_boundary_lambda", type=float, default=1.0)
    parser.add_argument("--tbdpen_weight_min", type=float, default=0.5)
    parser.add_argument("--tbdpen_weight_max", type=float, default=4.0)
    parser.add_argument("--tbdpen_weight_strength", type=float, default=1.0)
    parser.add_argument("--tbdpen_normalize_weights", action="store_true")
    parser.add_argument("--tbdpen_alpha_min", type=float, default=0.0)
    parser.add_argument("--tbdpen_alpha_max", type=float, default=5.0)
    parser.add_argument("--tbdpen_noise_scope", choices=["source", "all"], default="source")
    parser.add_argument("--tbdpen_label_smoothing", type=float, default=0.0)
    parser.add_argument("--tbdpen_kl_beta", type=float, default=0.05)
    parser.add_argument("--tbdpen_sam_rho", type=float, default=0.03)
    parser.add_argument("--tbdpen_sam_boundary_lambda", type=float, default=1.0)
    parser.add_argument("--tbdpen_sam_max_tokens", type=int, default=256)
    parser.add_argument("--tbdpen_lora_plus_lr_a", type=float, default=1e-4)
    parser.add_argument("--tbdpen_lora_plus_lr_b", type=float, default=8e-4)

    parser.add_argument("--use_auth_token", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args, extra_args = parser.parse_known_args()
    if args.srt_shrinkage is None:
        args.srt_shrinkage = "ss_diag" if args.router_type == "tbdpen" else "ridge"
    elif args.router_type == "sepia" and args.srt_shrinkage == "ss_diag":
        parser.error(
            "--srt_shrinkage ss_diag is implemented only by T-BDPEN; "
            "use --srt_shrinkage ridge with --router_type sepia"
        )
    # This launcher IS the intended pipeline for SuperNI / Long_Sequence. TRACE,
    # by contrast, has a preferred *causal* implementation
    # (run_sepia_trace_llama_cl.sh), so guard only actual TRACE runs — detected by
    # the data/TRACE-Benchmark data path — and let SuperNI/Long through unconditionally.
    _is_trace_run = "trace-benchmark" in str(args.data_dir).lower()
    _allow_legacy = os.environ.get("ALLOW_LEGACY_INDEPENDENT_TRACE") == "1"
    if _is_trace_run and not _allow_legacy:
        raise ValueError(
            "run_independent_trace_training.py is the legacy independent-expert "
            "launcher for TRACE, not the causal SigRoute implementation. Use "
            "run_sepia_trace_llama_cl.sh with TBDPEN_EXPERT_OPT=1 for paper TRACE "
            "runs. Set ALLOW_LEGACY_INDEPENDENT_TRACE=1 only to reproduce archived "
            "TRACE diagnostics. (SuperNI/Long_Sequence runs bypass this guard.)"
        )
    args.output_dir = args.output_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    if args.embedding_dir is not None:
        args.embedding_dir = args.embedding_dir.resolve()
    args.deepspeed = resolve_deepspeed_config_path(args.deepspeed)
    args.epochs_by_task = parse_epochs_by_task(args.epochs_by_task)
    args.gradient_accumulation_steps_by_task = parse_int_by_task(
        args.gradient_accumulation_steps_by_task,
        "--gradient_accumulation_steps_by_task",
    )
    args.per_device_train_batch_size_by_task = parse_int_by_task(
        args.per_device_train_batch_size_by_task,
        "--per_device_train_batch_size_by_task",
    )
    args.per_device_eval_batch_size_by_task = parse_int_by_task(
        args.per_device_eval_batch_size_by_task,
        "--per_device_eval_batch_size_by_task",
    )
    validate_model_name_or_path(args.model_name_or_path)
    if args.tbdpen_expert_opt and args.embedding_dir is None:
        raise ValueError("--embedding_dir is required when --tbdpen_expert_opt is enabled")
    # --tbdpen_expert_opt computes per-expert geometry (SRT-K, topology) for the
    # router; the SuperNI/Long pipeline relies on it. Only TRACE lacks the causal
    # prefix-router / frozen-expert context here (and that case is blocked above).
    if _is_trace_run and args.tbdpen_expert_opt and not _allow_legacy:
        raise ValueError(
            "The independent TRACE launcher cannot run paper SigRoute geometry or DR: "
            "it has no causal prefix router checkpoint or frozen old experts. Use "
            "run_sepia_trace_llama_cl.sh with TBDPEN_EXPERT_OPT=1 instead."
        )
    if args.max_source_length + args.max_target_length > LLAMA2_CONTEXT_LENGTH:
        raise ValueError(
            "Invalid length budget for LLaMA-2: "
            f"max_source_length + max_target_length = "
            f"{args.max_source_length + args.max_target_length}, "
            f"but context length is {LLAMA2_CONTEXT_LENGTH}. "
            f"Recommended default is {DEFAULT_MAX_SOURCE_LENGTH}+{DEFAULT_MAX_TARGET_LENGTH}."
        )
    args.full_task_order = parse_task_order(args.order, args.task_order)
    tasks = resolve_requested_tasks(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "mode": args.mode,
        "launcher": args.launcher,
        "model_name_or_path": args.model_name_or_path,
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "tasks": tasks,
        "defaults": {
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "lora_target_layer_start": args.lora_target_layer_start,
            "lora_target_layer_end": args.lora_target_layer_end,
            "train_lora_only": args.train_lora_only,
            "tokenizer_use_fast": args.tokenizer_use_fast,
            "tokenizer_truncation_side": args.tokenizer_truncation_side,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "per_device_train_batch_size_by_task": args.per_device_train_batch_size_by_task,
            "per_device_eval_batch_size": args.per_device_eval_batch_size,
            "per_device_eval_batch_size_by_task": args.per_device_eval_batch_size_by_task,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "gradient_accumulation_steps_by_task": args.gradient_accumulation_steps_by_task,
            "learning_rate": args.learning_rate,
            "num_train_epochs": args.num_train_epochs,
            "eval_every_epochs": args.eval_every_epochs,
            "trace_early_stopping_patience": args.trace_early_stopping_patience,
            "trace_early_stopping_min_delta": args.trace_early_stopping_min_delta,
            "epochs_by_task": args.epochs_by_task,
            "max_source_length": args.max_source_length,
            "max_target_length": args.max_target_length,
            "max_new_tokens": args.max_new_tokens,
            "tbdpen_expert_opt": args.tbdpen_expert_opt,
            "embedding_dir": str(args.embedding_dir) if args.embedding_dir else None,
            "tbdpen_expert_geometry_tasks": None,
            "tbdpen_weight_strength": args.tbdpen_weight_strength,
            "tbdpen_normalize_weights": args.tbdpen_normalize_weights,
            "tbdpen_noise_scope": args.tbdpen_noise_scope,
            "tbdpen_label_smoothing": args.tbdpen_label_smoothing,
            "til_degradation": args.til_degradation,
            "srt_K_components": args.srt_K_components,
        },
        "extra_args": extra_args,
    }
    with (args.output_dir / "independent_training_config.json").open("w", encoding="utf-8") as fout:
        json.dump(manifest, fout, ensure_ascii=False, indent=2)

    for pos, task_name in enumerate(tasks):
        log_name = "train_eval.log"
        cmd, output_dir = build_task_command(
            args=args,
            task_name=task_name,
            task_pos=pos,
            extra_args=extra_args,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        print("\n" + "=" * 80, flush=True)
        print(f"[INDEPENDENT] task={task_name} output={output_dir}", flush=True)

        checkpoint_dir = output_dir / "saved_weights"
        prediction_path = args.output_dir / "predictions" / f"results-0-0-{task_name}.json"
        if (
            args.smart_resume
            and args.mode == "train_eval"
            and not args.dry_run
            and checkpoint_complete(
                checkpoint_dir,
                router_type=args.router_type,
                require_router=False,
            )
        ):
            if prediction_file_complete(prediction_path):
                print(
                    f"[RESUME] complete checkpoint and prediction found for {task_name}; skipping",
                    flush=True,
                )
                continue

            print(
                f"[RESUME] checkpoint found for {task_name}, prediction missing/incomplete; "
                "running eval_only",
                flush=True,
            )
            original_mode = args.mode
            original_skip = args.skip_existing_predictions
            args.mode = "eval_only"
            args.skip_existing_predictions = True
            cmd, output_dir = build_task_command(
                args=args,
                task_name=task_name,
                task_pos=pos,
                extra_args=extra_args,
            )
            log_name = "eval_only.log"
            args.mode = original_mode
            args.skip_existing_predictions = original_skip

        print("[COMMAND] " + shlex.join(cmd), flush=True)
        if args.dry_run:
            continue

        log_path = output_dir / log_name
        env = os.environ.copy()
        env.setdefault("WANDB_MODE", "offline")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                cmd,
                cwd=str(TIL_DIR),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                log_file.write(line)
            return_code = proc.wait()
        if return_code != 0:
            raise SystemExit(f"Task {task_name} failed with exit code {return_code}. Log: {log_path}")

    if not args.dry_run:
        write_independent_summary(args.output_dir, tasks)


if __name__ == "__main__":
    main()
