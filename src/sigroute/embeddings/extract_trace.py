#!/usr/bin/env python3
"""Cache TRACE route embeddings from the same frozen LLaMA path SigRoute routes in."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from transformers import AutoTokenizer


THIS_DIR = Path(__file__).resolve().parent
TIL_DIR = THIS_DIR.parent.parent.parent
SRC_DIR = TIL_DIR / "src"
ENTRYPOINTS_DIR = TIL_DIR / "entrypoints"
for path in (TIL_DIR, SRC_DIR, ENTRYPOINTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.sigroute.backbone.frozen import FrozenLlamaExtractor  # noqa: E402
from src.sigroute.backbone.route_extractor import (  # noqa: E402
    extract_route_embeddings_from_texts,
    resolve_srt_profile,
)
from run_sepia_llama_cl import load_hf_causal_lm  # noqa: E402
from run_sepia_trace_llama_cl import (  # noqa: E402
    build_trace_split_samples,
    render_prompt,
)


TRACE_ORDERS = {
    "order1": [
        "C-STANCE",
        "FOMC",
        "MeetingBank",
        "Py150",
        "ScienceQA",
        "NumGLUE-cm",
        "NumGLUE-ds",
        "20Minuten",
    ],
    "order2": [
        "NumGLUE-cm",
        "NumGLUE-ds",
        "FOMC",
        "20Minuten",
        "C-STANCE",
        "Py150",
        "MeetingBank",
        "ScienceQA",
    ],
}

LLAMA2_CONTEXT_LENGTH = 4096


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_tasks(order: str, task_order: str | None) -> list[str]:
    if task_order:
        return parse_csv(task_order)
    key = order.lower()
    if key in {"trace1", "tracer1", "canonical", "standard"}:
        key = "order1"
    if key in {"trace2", "tracer2"}:
        key = "order2"
    if key not in TRACE_ORDERS:
        raise ValueError(f"Unknown order={order!r}; use order1/order2 or --task_order")
    return list(TRACE_ORDERS[key])


def split_sample_limit(split: str, args: argparse.Namespace) -> int | None:
    if split == "train":
        return args.max_train_samples
    if split in {"dev", "eval", "validation"}:
        return args.max_eval_samples
    if split == "test":
        return args.max_test_samples
    return None


def save_split(
    out_path: Path,
    embeddings: np.ndarray,
    samples: list[dict],
    task_name: str,
    split: str,
    save_text: bool,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample_ids = np.array([str(s["Instance"].get("id", i)) for i, s in enumerate(samples)])
    task_names = np.array([task_name] * len(samples))
    payload = {
        "embeddings": embeddings.astype(np.float32, copy=False),
        "task_names": task_names,
        "sample_ids": sample_ids,
    }
    if save_text:
        payload["prompts"] = np.array([render_prompt(s) for s in samples])
    np.savez_compressed(out_path, **payload)

    meta = {
        "task": task_name,
        "split": split,
        "num_samples": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "file": str(out_path),
        "contains_labels": False,
        "contains_prompts": bool(save_text),
    }
    with out_path.with_suffix(".json").open("w", encoding="utf-8") as fout:
        json.dump(meta, fout, ensure_ascii=False, indent=2)


def extract_task_split(
    *,
    encoder: FrozenLlamaExtractor,
    tokenizer,
    data_dir: Path,
    output_dir: Path,
    task_name: str,
    split: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    samples = build_trace_split_samples(
        data_dir=data_dir,
        task_name=task_name,
        split=split,
        max_num_instances=split_sample_limit(split, args),
    )
    prompts = [render_prompt(sample) for sample in samples]
    max_length, add_special_tokens = resolve_srt_profile(
        args.srt_profile,
        args.max_source_length,
    )
    print(
        f"[EXTRACT] {task_name}/{split}: n={len(prompts)}, "
        f"max_length={max_length}, add_special_tokens={add_special_tokens}"
    )
    embeddings = extract_route_embeddings_from_texts(
        encoder_frozen=encoder,
        tokenizer=tokenizer,
        texts=prompts,
        batch_size=args.batch_size,
        max_length=max_length,
        device=device,
        add_special_tokens=add_special_tokens,
    )
    out_path = output_dir / task_name / f"{split}.npz"
    save_split(out_path, embeddings, samples, task_name, split, args.save_text)
    print(f"[EXTRACT] saved {out_path} shape={tuple(embeddings.shape)}")
    return {
        "task": task_name,
        "split": split,
        "num_samples": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "path": str(out_path),
    }


def iter_requested_splits(splits: Iterable[str]) -> list[str]:
    normalized = []
    for split in splits:
        s = split.strip()
        if not s:
            continue
        if s in {"eval", "validation"}:
            s = "dev"
        normalized.append(s)
    return list(dict.fromkeys(normalized))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract frozen-LLaMA TRACE route embeddings for standalone routing experiments."
    )
    parser.add_argument("--model_name_or_path", "--model", type=str, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--order", type=str, default="order1")
    parser.add_argument("--task_order", type=str, default=None)
    parser.add_argument("--splits", type=str, default="train,dev,test")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_source_length", type=int, default=LLAMA2_CONTEXT_LENGTH)
    parser.add_argument(
        "--srt_profile",
        type=str,
        default="runtime_llama",
        choices=["runtime_llama", "legacy_ablation"],
    )
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--fp32", dest="bf16", action="store_false")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_auth_token", action="store_true")
    parser.add_argument("--save_text", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    tasks = resolve_tasks(args.order, args.task_order)
    splits = iter_requested_splits(parse_csv(args.splits))
    token = True if args.use_auth_token else None
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    device = torch.device(args.device)

    print(f"[LOAD] tokenizer: {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        # LLaMA-3 ships only a fast (tiktoken) tokenizer; the llama3 wrapper sets
        # SEPIA_TOKENIZER_USE_FAST=1. No env (LLaMA-2) → False, unchanged.
        use_fast=(os.environ.get("SEPIA_TOKENIZER_USE_FAST") == "1"),
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.bos_token
    tokenizer.padding_side = "left"

    print(f"[LOAD] frozen causal LM: {args.model_name_or_path}")
    hf_model = load_hf_causal_lm(args.model_name_or_path, token=token, dtype=dtype)
    decoder = hf_model.model if hasattr(hf_model, "model") else hf_model
    encoder = FrozenLlamaExtractor(decoder).to(device)
    encoder.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "model_name_or_path": args.model_name_or_path,
        "data_dir": str(args.data_dir),
        "order": args.order,
        "task_order": tasks,
        "splits": splits,
        "srt_profile": args.srt_profile,
        "max_source_length": args.max_source_length,
        "batch_size": args.batch_size,
        "dtype": "bf16" if args.bf16 else "fp32",
        "tokenizer_padding_side": tokenizer.padding_side,
        "tokenizer_pad_token_id": tokenizer.pad_token_id,
    }
    with (args.output_dir / "embedding_run_config.json").open("w", encoding="utf-8") as fout:
        json.dump(run_meta, fout, ensure_ascii=False, indent=2)

    index = []
    for task_name in tasks:
        for split in splits:
            index.append(
                extract_task_split(
                    encoder=encoder,
                    tokenizer=tokenizer,
                    data_dir=args.data_dir,
                    output_dir=args.output_dir,
                    task_name=task_name,
                    split=split,
                    args=args,
                    device=device,
                )
            )

    with (args.output_dir / "index.json").open("w", encoding="utf-8") as fout:
        json.dump(index, fout, ensure_ascii=False, indent=2)
    print(f"[DONE] wrote embedding cache to {args.output_dir}")


if __name__ == "__main__":
    main()
