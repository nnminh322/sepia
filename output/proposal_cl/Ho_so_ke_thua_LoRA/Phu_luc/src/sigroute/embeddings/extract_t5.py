"""
Stage 1 — extract frozen T5-encoder embeddings for the SigRoute signatures/router.

For every task (dataset folder) under ``<data_root>/<benchmark>/`` this reads the
``train.json`` split, rebuilds the **same source text** the trainer feeds the model
(``instruction.format(input)`` in the SuperNI / Long_Sequence format), runs it through
a **frozen ``T5EncoderModel``**, and mean-pools ``last_hidden_state`` over the attention
mask — the identical embedding space the router signatures and geometry-guided loss use.

Output layout (consumed by t5_sepia_trainer's geometry loader):
    ``<output_dir>/<model_short>/<benchmark>/<task>/train.npz``  with key ``embeddings`` (N, d).

Usage:
    python extract_embeddings_t5.py --model google/flan-t5-large --data_root ./data/CL_Benchmark \
        --output_dir ./data/embeddings_t5 --benchmarks SuperNI --max_length 512
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np
import torch
from transformers import AutoTokenizer, T5EncoderModel

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[3]))  # TIL root
from src.sigroute.data.cl_datasets import _definition, _instruction  # same prompt format as training


def _iter_tasks(data_root: str, benchmark: str) -> List[str]:
    bdir = os.path.join(data_root, benchmark)
    if not os.path.isdir(bdir):
        return []
    return [
        name
        for name in sorted(os.listdir(bdir))
        if os.path.exists(os.path.join(bdir, name, "train.json"))
    ]


def _build_sources(data: dict, benchmark: str) -> List[str]:
    definition = _definition(data, benchmark)
    instruction = _instruction(benchmark, definition)
    sources = []
    for inst in data["Instances"]:
        try:
            sources.append(instruction.format(inst["input"]))
        except Exception:
            sources.append(instruction)
    return sources


@torch.no_grad()
def _embed(model, tokenizer, sources: List[str], max_length: int, batch_size: int, device: str) -> np.ndarray:
    out = []
    for i in range(0, len(sources), batch_size):
        chunk = sources[i : i + batch_size]
        enc = tokenizer(chunk, max_length=max_length, truncation=True, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        out.append(pooled.float().cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, model.config.d_model), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract frozen T5 encoder embeddings")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--benchmarks", default="SuperNI", help="comma-separated (SuperNI,Long_Sequence)")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_num_instances", type=int, default=0, help="0 = all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--splits",
        default="train",
        help="comma-separated splits to embed (train,dev,test). Default 'train' keeps the "
        "training pipeline unchanged; pass 'test' for the offline routing probe.",
    )
    args = ap.parse_args()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    model_short = args.model.rstrip("/").split("/")[-1]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print(f"[extract] loading frozen T5EncoderModel: {args.model}")
    model = T5EncoderModel.from_pretrained(args.model).to(args.device).eval()

    for benchmark in [b.strip() for b in args.benchmarks.split(",") if b.strip()]:
        tasks = _iter_tasks(args.data_root, benchmark)
        if not tasks:
            print(f"[extract] no tasks under {args.data_root}/{benchmark}; skipping")
            continue
        print(f"[extract] {benchmark}: {len(tasks)} tasks")
        for task in tasks:
            for split in splits:
                split_path = os.path.join(args.data_root, benchmark, task, f"{split}.json")
                if not os.path.exists(split_path):
                    print(f"[extract]   {task}/{split}.json missing; skipping this split")
                    continue
                out_npz = os.path.join(args.output_dir, model_short, benchmark, task, f"{split}.npz")
                if os.environ.get("EXTRACT_FORCE") != "1" and os.path.exists(out_npz) and os.path.getsize(out_npz) > 0:
                    print(f"[extract]   {task}/{split}: cached; skip (set EXTRACT_FORCE=1 to redo)")
                    continue
                _raw = open(split_path, encoding="utf-8-sig").read().strip()  # utf-8-sig strips BOM
                if not _raw:
                    raise ValueError(
                        f"[extract] EMPTY data file: {split_path} (task {task!r}). "
                        f"Its {split}.json has no content — re-upload/regenerate this task's data."
                    )
                try:
                    data = json.loads(_raw)
                except json.JSONDecodeError as primary_err:
                    # tolerate JSON-Lines (one instance per line); if that also fails,
                    # surface the *original* error with enough context to diagnose a
                    # corrupted/truncated download instead of a bare "char 0" traceback.
                    try:
                        data = {"Instances": [json.loads(l) for l in _raw.splitlines() if l.strip()]}
                    except json.JSONDecodeError:
                        raise ValueError(
                            f"[extract] {split_path} is not valid JSON or JSON-Lines "
                            f"(task {task!r}, {len(_raw)} bytes). "
                            f"First 200 chars: {_raw[:200]!r}. "
                            f"Likely a truncated/corrupted clone — re-download this file. "
                            f"Original error: {primary_err}"
                        ) from primary_err
                if args.max_num_instances and args.max_num_instances > 0:
                    data["Instances"] = data["Instances"][: args.max_num_instances]
                sources = _build_sources(data, benchmark)
                emb = _embed(model, tokenizer, sources, args.max_length, args.batch_size, args.device)

                out_dir = os.path.join(args.output_dir, model_short, benchmark, task)
                os.makedirs(out_dir, exist_ok=True)
                np.savez_compressed(os.path.join(out_dir, f"{split}.npz"), embeddings=emb)
                print(f"[extract]   {task}/{split}: {emb.shape} -> {out_dir}/{split}.npz")

    print("[extract] done.")


if __name__ == "__main__":
    main()
