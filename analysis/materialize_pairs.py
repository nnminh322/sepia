#!/usr/bin/env python3
"""Materialize only prediction-cache pairs missing from an offline router report.

This utility never trains an expert.  It validates and loads one frozen T5-LoRA
bank once, reads ``missing_pairs`` from a copula/ASA JSON report, generates each
missing full task-by-expert cache, and writes the same positional JSONL format
used by continual evaluation.  Partial-example caches and synthetic fallbacks
are forbidden because cached AP/FT joins by test-example index.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, set_seed

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.sigroute.backbone.t5 as backbone  # noqa: E402
import src.sigroute.expert.bank as expert_bank
from src.sigroute.data.cl_datasets import ListDataset, Seq2SeqCollator, load_cl_dataset
from src.sigroute.evaluation.prediction_cache import (
    build_manifest,
    examples_identity,
    value_identity,
)
from src.sigroute.ablation.regret_cache import _decode
from src.sigroute.ablation.predict_ap import load_final_predictions
from src.sigroute.ablation.config import (
    ORDERS,
    normalize_order,
    order_benchmark,
    order_tag,
)
from src.sigroute.ablation.expert_bank_check import validate_expert_bank  # noqa: E402


def _missing_pairs(
    report_path: Path,
    variant: str,
    *,
    order: str,
    expert_run_dir: Path,
) -> list[tuple[str, int]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if str(report.get("order")) != order:
        raise ValueError(
            f"Report/order mismatch: report has {report.get('order')!r}, requested {order!r}. "
            "Do not materialize prediction pairs from a different task order."
        )
    report_expert = report.get("expert_run_dir")
    if report_expert is not None and Path(str(report_expert)).resolve() != expert_run_dir.resolve():
        raise ValueError(
            "Report/expert-run mismatch:\n"
            f"  report: {Path(str(report_expert)).resolve()}\n"
            f"  requested: {expert_run_dir.resolve()}\n"
            "Rerun the copula pilot with this exact --expert-run-dir before materializing pairs."
        )
    matches = [row for row in report.get("results", []) if row.get("variant") == variant]
    if len(matches) != 1:
        raise ValueError(f"Expected one {variant!r} row in {report_path}, found {len(matches)}")
    apft = matches[0].get("apft")
    if apft is None:
        raise ValueError("Report was run without --expert-run-dir; missing cache pairs are unknown")
    if apft.get("available"):
        return []
    if apft.get("error"):
        raise RuntimeError(
            "[PAIR-PREFLIGHT] BLOCKED: the copula pilot could not open the completed "
            "expert run, so it could not identify missing prediction pairs.\n"
            f"{apft['error']}\n"
            "Fix or restore the exact expert run (including "
            "outputs/<T>-<last_task>/predict_predictions.jsonl), rerun the copula "
            "pilot with that --expert-run-dir, then run this materializer."
        )
    pairs = {(str(row["task"]), int(row["expert_idx"])) for row in apft.get("missing_pairs", [])}
    if not pairs:
        raise RuntimeError(
            "[PAIR-PREFLIGHT] BLOCKED: AP/FT is unavailable, but the report has neither "
            "missing_pairs nor a scorer error. The report is incomplete or from an older "
            "pilot; rerun run_copula_routing_pilot.py and use its newly written JSON report."
        )
    return sorted(pairs)


def _load_bank(args: argparse.Namespace, tasks: list[str], bank: dict):
    dtype = torch.bfloat16 if args.bf16 else None
    model, _ = backbone.build_sepia_t5(
        args.model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        cur_task_id=len(tasks) - 1,
        torch_dtype=dtype,
        attach_encoder=False,
    )
    for idx, saved in enumerate(bank["sources"]):
        a_state = torch.load(saved / "lora_weights_A.pt", map_location="cpu", weights_only=True)
        b_state = torch.load(saved / "lora_weights_B.pt", map_location="cpu", weights_only=True)
        expert_bank.load_previous_expert(model, a_state, b_state)
        print(f"[PAIR-CACHE] loaded expert {idx + 1:02d}/{len(tasks)}: {saved}", flush=True)
    device = torch.device(args.device)
    if dtype is None:
        model.to(device)
    else:
        # LoRA tensors loaded from checkpoints may be fp32 even when the base T5
        # was constructed in bf16.  Cast after loading the full bank so adapter
        # matmuls see the same dtype as the hidden states during generation.
        model.to(device=device, dtype=dtype)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    return model


def _load_exact_test_examples(args: argparse.Namespace, order: str, tasks: list[str]) -> dict[str, list[dict]]:
    config_root = ROOT / f"data/t5_configs/gen_script_{order_benchmark(order)}_{order_tag(order)}_t5_configs"
    final_config = config_root / tasks[-1]
    if not final_config.is_dir():
        raise FileNotFoundError(f"Final cumulative task config is missing: {final_config}")
    # Reproduce final-round positional order, then split by task exactly as run_t5_sepia.py.
    random.seed(args.seed)
    examples = load_cl_dataset(str(args.data_dir), str(final_config), "test", max_num_instances=None)
    grouped: dict[str, list[dict]] = OrderedDict((task, []) for task in tasks)
    for example in examples:
        task = str(example["Dataset"])
        if task not in grouped:
            raise ValueError(f"Unexpected task {task!r} in final cumulative test config")
        grouped[task].append(example)

    final_predictions = load_final_predictions(str(args.expert_run_dir), tasks)
    for task in tasks:
        cached_refs = [str(row["label"]) for row in final_predictions[task]]
        loaded_refs = [str(row["Instance"]["label"]) for row in grouped[task]]
        if cached_refs != loaded_refs:
            raise ValueError(
                f"Final-run/test-config alignment failed for {task}: "
                f"loaded={len(loaded_refs)}, final_predictions={len(cached_refs)}"
            )
    print(f"[PAIR-PREFLIGHT] exact final test order verified: {len(examples)} examples", flush=True)
    return grouped


def _valid_existing(path: Path, expected: int) -> bool:
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as stream:
        count = sum(1 for line in stream if line.strip())
    if count != expected:
        raise ValueError(f"Incomplete existing cache {path}: {count} rows != {expected}")
    return True


def run(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    if args.all_pairs:
        # Full T x T enumeration (random-routing floor / oracle ceiling need the
        # complete expert-by-task matrix). The pending-filter below still skips
        # every (task, expert) pair already present in pred_cache.
        pairs = [(task, expert) for task in tasks for expert in range(len(tasks))]
    else:
        if args.report is None:
            raise SystemExit("--report is required unless --all-pairs is given")
        pairs = _missing_pairs(
            args.report,
            args.variant,
            order=order,
            expert_run_dir=args.expert_run_dir,
        )
    if not pairs:
        print(f"[PAIR-CACHE-READY] {args.variant} already has complete AP/FT cache", flush=True)
        return
    invalid = [(task, expert) for task, expert in pairs if task not in tasks or not 0 <= expert < len(tasks)]
    if invalid:
        raise ValueError(f"Invalid task/expert pairs in report: {invalid}")

    cache_root = args.expert_run_dir / "outputs" / "pred_cache"
    set_seed(args.seed)
    grouped = _load_exact_test_examples(args, order, tasks)
    pending: list[tuple[str, int]] = []
    for task, expert in pairs:
        path = cache_root / task / f"expert_{expert}.jsonl"
        if not _valid_existing(path, len(grouped[task])):
            pending.append((task, expert))
    if not pending:
        print("[PAIR-CACHE-READY] all reported pairs already exist; rerun the scorer", flush=True)
        return

    bank = validate_expert_bank(args.expert_run_dir, tasks, order=order)
    print(
        f"[PAIR-PREFLIGHT] PASS: experts={len(tasks)} pending_pairs={len(pending)} "
        f"fingerprint={bank['fingerprint']}",
        flush=True,
    )
    model = _load_bank(args, tasks, bank)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.model_max_length = int(1e9)
    collator = Seq2SeqCollator(
        tokenizer=tokenizer,
        model=model,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        pad_to_multiple_of=8 if args.bf16 else None,
    )
    device = torch.device(args.device)
    model_info = {
        "model_name_or_path": args.model,
        "model_config": value_identity(model.config.to_dict()),
        "model_commit": getattr(model.config, "_commit_hash", None),
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "name_or_path": getattr(tokenizer, "name_or_path", None),
            "vocab_size": len(tokenizer),
            "special_tokens": {key: str(value) for key, value in tokenizer.special_tokens_map.items()},
            "commit": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        },
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "dtype": str(next(model.parameters()).dtype),
    }
    generation_info = {
        "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length,
        "generation_max_length": args.generation_max_length,
        "num_beams": 1,
    }

    for pair_idx, (task, expert_idx) in enumerate(pending, 1):
        examples = grouped[task]
        loader = DataLoader(ListDataset(examples), batch_size=args.batch_size, shuffle=False, collate_fn=collator)
        predictions: list[str] = []
        print(
            f"[PAIR-CACHE] START {pair_idx:02d}/{len(pending)} task={task} "
            f"expert={expert_idx} examples={len(examples)} batches={len(loader)}",
            flush=True,
        )
        with torch.inference_mode():
            for batch_idx, batch in enumerate(loader, 1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                routing = expert_bank.one_hot_routing([expert_idx] * len(input_ids), len(tasks), device)
                expert_bank.set_routing_weights(model, routing)
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=args.generation_max_length,
                    num_beams=1,
                )
                predictions.extend(_decode(generated, tokenizer))
                if batch_idx == 1 or batch_idx == len(loader) or batch_idx % 20 == 0:
                    print(
                        f"[PAIR-CACHE] task={task} expert={expert_idx} "
                        f"batch={batch_idx}/{len(loader)} rows={len(predictions)}/{len(examples)}",
                        flush=True,
                    )
        expert_bank.set_routing_weights(model, None)
        if len(predictions) != len(examples):
            raise RuntimeError(f"Generated {len(predictions)} rows for {len(examples)} examples")

        out = cache_root / task / f"expert_{expert_idx}.jsonl"
        manifest_path = cache_root / task / f"expert_{expert_idx}.manifest.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".tmp.{os.getpid()}")
        manifest_tmp = manifest_path.with_name(manifest_path.name + f".tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as stream:
            for prediction in predictions:
                stream.write(json.dumps({"prediction": prediction}, ensure_ascii=False) + "\n")
        manifest = build_manifest(
            task_name=task,
            expert_idx=expert_idx,
            expert_checkpoint=bank["expert_checkpoints"][expert_idx],
            examples=examples_identity(examples),
            model=model_info,
            generation=generation_info,
            expert_source=str(bank["sources"][expert_idx]),
        )
        manifest_tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out)
        os.replace(manifest_tmp, manifest_path)
        print(f"[PAIR-CACHE] wrote {out}", flush=True)

    print(f"[PAIR-CACHE-READY] completed {len(pending)} full task-expert caches", flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order", required=True)
    ap.add_argument("--report", type=Path, default=None,
                    help="copula-pilot report listing missing pairs; optional with --all-pairs")
    ap.add_argument("--all-pairs", action="store_true",
                    help="generate the complete T x T (task, expert) matrix, "
                         "skipping pairs already cached (random/oracle ladder rows)")
    ap.add_argument("--variant", default="copula_fixed_r8")
    ap.add_argument("--expert-run-dir", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--max-source-length", type=int, default=512)
    ap.add_argument("--max-target-length", type=int, default=50)
    ap.add_argument("--generation-max-length", type=int, default=50)
    ap.add_argument("--bf16", action="store_true")
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
