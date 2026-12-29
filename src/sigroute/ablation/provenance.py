#!/usr/bin/env python3
"""Validate provenance before smart-skipping a T5 ablation round."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sigroute.evaluation.prediction_cache import (  # noqa: E402
    checkpoint_identity,
    router_checkpoint_identity,
)


def _resolved(path: str | None) -> str | None:
    if not path:
        return None
    return str(Path(path).expanduser().resolve())


def _read(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"manifest is missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"cannot read manifest {path}: {exc}") from exc


def _expect(actual, expected, label: str, errors: list[str]) -> None:
    if actual != expected:
        errors.append(f"{label}: expected {expected!r}, found {actual!r}")


def validate_train(args: argparse.Namespace) -> list[str]:
    data = _read(args.manifest)
    errors: list[str] = []
    _expect(data.get("ablation"), args.ablation, "ablation", errors)
    _expect(data.get("mode"), "train", "mode", errors)
    _expect(data.get("model"), args.model, "model", errors)
    _expect(int(data.get("lora_r", -1)), args.lora_r, "lora_r", errors)
    _expect(float(data.get("lora_alpha", -1)), args.lora_alpha, "lora_alpha", errors)
    _expect(float(data.get("lora_dropout", -1)), args.lora_dropout, "lora_dropout", errors)
    _expect(int(data.get("seed", -1)), args.seed, "seed", errors)
    _expect(data.get("task"), args.task, "task", errors)
    _expect(data.get("task_prefix"), args.task_prefix.split(","), "task prefix", errors)
    _expect(int(data.get("srt_max_emb_samples", -1)), args.srt_max_emb_samples, "SRT sample cap", errors)
    _expect(_resolved(data.get("router_source_path")), _resolved(args.router_source), "router source", errors)
    expected_router_source_identity = (
        router_checkpoint_identity(args.router_source) if args.router_source else None
    )
    _expect(
        data.get("router_source_identity"),
        expected_router_source_identity,
        "router source content",
        errors,
    )
    saved_dir = args.manifest.parent
    expected_artifact = {
        "expert": checkpoint_identity(saved_dir),
        "router": router_checkpoint_identity(saved_dir),
    }
    _expect(data.get("artifact_identity"), expected_artifact, "saved artifact content", errors)
    expected_protocol = {
        "per_device_train_batch_size": args.train_bsz,
        "per_device_eval_batch_size": args.eval_bsz,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.epochs,
        "lr_scheduler_type": args.lr_scheduler,
        "warmup_steps": args.warmup_steps,
        "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length,
        "generation_max_length": args.generation_max_length,
        "bf16": bool(args.bf16),
        "fp16": False,
        "gradient_checkpointing": bool(args.gradient_checkpointing),
    }
    _expect(data.get("training_protocol"), expected_protocol, "training protocol", errors)
    recorded_env = data.get("tbdpen_t5_env", {})
    current_env = {
        key: value for key, value in sorted(os.environ.items())
        if key.startswith("TBDPEN_T5_")
    }
    # Compare every method variable present in either side. Runtime-only provenance
    # labels are deliberately excluded from the TBDPEN_T5 namespace.
    for key in sorted(set(recorded_env) | set(current_env)):
        _expect(recorded_env.get(key), current_env.get(key), f"environment {key}", errors)
    return errors


def validate_eval(args: argparse.Namespace) -> list[str]:
    data = _read(args.manifest)
    errors: list[str] = []
    _expect(data.get("ablation"), args.ablation, "ablation", errors)
    _expect(data.get("mode"), "cross_eval", "mode", errors)
    _expect(data.get("model"), args.model, "model", errors)
    _expect(int(data.get("lora_r", -1)), args.lora_r, "lora_r", errors)
    _expect(float(data.get("lora_alpha", -1)), args.lora_alpha, "lora_alpha", errors)
    _expect(float(data.get("lora_dropout", -1)), args.lora_dropout, "lora_dropout", errors)
    _expect(int(data.get("seed", -1)), args.seed, "seed", errors)
    _expect(data.get("task"), args.task, "task", errors)
    _expect(data.get("task_prefix"), args.task_prefix.split(","), "task prefix", errors)
    previous_experts = [item for item in args.previous_experts.split(",") if item]
    _expect(
        [_resolved(item) for item in data.get("previous_lora_paths", [])],
        [_resolved(item) for item in previous_experts],
        "previous experts",
        errors,
    )
    _expect(_resolved(data.get("current_lora_path")), _resolved(args.current_expert), "current expert", errors)
    _expect(_resolved(data.get("router_path")), _resolved(args.router), "router", errors)
    _expect(_resolved(data.get("prediction_cache_dir")), _resolved(args.prediction_cache), "prediction cache", errors)
    expected_expert_ids = [
        checkpoint_identity(path) for path in [*previous_experts, args.current_expert]
    ]
    _expect(data.get("expert_checkpoint_ids"), expected_expert_ids, "expert content", errors)
    _expect(
        data.get("router_checkpoint_id"),
        router_checkpoint_identity(args.router),
        "router content",
        errors,
    )
    expected_protocol = {
        "per_device_eval_batch_size": args.eval_bsz,
        "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length,
        "generation_max_length": args.generation_max_length,
    }
    _expect(data.get("evaluation_protocol"), expected_protocol, "evaluation protocol", errors)
    recorded_env = data.get("tbdpen_t5_env", {})
    current_env = {
        key: value for key, value in sorted(os.environ.items())
        if key.startswith("TBDPEN_T5_")
    }
    for key in sorted(set(recorded_env) | set(current_env)):
        _expect(recorded_env.get(key), current_env.get(key), f"environment {key}", errors)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--ablation", required=True)
    train.add_argument("--model", required=True)
    train.add_argument("--lora-r", type=int, required=True)
    train.add_argument("--lora-alpha", type=float, required=True)
    train.add_argument("--lora-dropout", type=float, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--task", required=True)
    train.add_argument("--task-prefix", required=True)
    train.add_argument("--srt-max-emb-samples", type=int, required=True)
    train.add_argument("--router-source", default=None)
    train.add_argument("--train-bsz", type=int, required=True)
    train.add_argument("--eval-bsz", type=int, required=True)
    train.add_argument("--grad-accum", type=int, required=True)
    train.add_argument("--learning-rate", type=float, required=True)
    train.add_argument("--epochs", type=float, required=True)
    train.add_argument("--lr-scheduler", required=True)
    train.add_argument("--warmup-steps", type=int, required=True)
    train.add_argument("--max-source-length", type=int, required=True)
    train.add_argument("--max-target-length", type=int, required=True)
    train.add_argument("--generation-max-length", type=int, required=True)
    train.add_argument("--bf16", type=int, choices=(0, 1), required=True)
    train.add_argument("--gradient-checkpointing", type=int, choices=(0, 1), required=True)

    evaluate = sub.add_parser("eval")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--ablation", required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--lora-r", type=int, required=True)
    evaluate.add_argument("--lora-alpha", type=float, required=True)
    evaluate.add_argument("--lora-dropout", type=float, required=True)
    evaluate.add_argument("--seed", type=int, required=True)
    evaluate.add_argument("--task", required=True)
    evaluate.add_argument("--task-prefix", required=True)
    evaluate.add_argument("--current-expert", required=True)
    evaluate.add_argument("--previous-experts", default="")
    evaluate.add_argument("--router", required=True)
    evaluate.add_argument("--prediction-cache", required=True)
    evaluate.add_argument("--eval-bsz", type=int, required=True)
    evaluate.add_argument("--max-source-length", type=int, required=True)
    evaluate.add_argument("--max-target-length", type=int, required=True)
    evaluate.add_argument("--generation-max-length", type=int, required=True)

    args = parser.parse_args()
    try:
        errors = validate_train(args) if args.command == "train" else validate_eval(args)
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise SystemExit(f"[ablation-provenance] {exc}") from exc
    if errors:
        formatted = "\n  - ".join(errors)
        raise SystemExit(f"[ablation-provenance] incompatible artifact:\n  - {formatted}")
    print(f"[ablation-provenance] compatible: {args.manifest}")


if __name__ == "__main__":
    main()
