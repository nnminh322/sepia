#!/usr/bin/env python3
"""Cache held-out cross-expert losses for conditional-regret routing.

The cache is built only from each current task's deterministic dev prefix.  It
loads an already trained frozen LoRA bank and never updates an expert.  Decoded
loss (1-EM on Long, 1-RougeL on SuperNI) is the default supervision because it
matches the paper's AP metric; optional token-mean NLL is stored as a control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.sigroute.backbone.t5 as backbone
import src.sigroute.expert.bank as expert_bank
from src.sigroute.data.cl_datasets import ListDataset, Seq2SeqCollator, load_cl_dataset
from src.sigroute.evaluation.metrics_text import exact_match_score, rougeL_score
from src.sigroute.evaluation.prediction_cache import examples_identity
from src.sigroute.ablation.config import (
    ORDERS,
    REGRET_CACHE_PROTOCOL,
    normalize_order,
    order_benchmark,
    order_tag,
)
from src.sigroute.ablation.expert_bank_check import validate_expert_bank


PROTOCOL = REGRET_CACHE_PROTOCOL


def _fingerprint(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _decode(token_ids: torch.Tensor, tokenizer) -> list[str]:
    values = token_ids.detach().cpu().numpy()
    values = np.where(values < 0, tokenizer.pad_token_id, values)
    return [text.strip() for text in tokenizer.batch_decode(values, skip_special_tokens=True)]


def _decoded_loss(metric: str, prediction: str, reference: str) -> float:
    if metric == "exact_match":
        return 1.0 - float(exact_match_score(prediction, reference))
    return 1.0 - float(rougeL_score(prediction, reference))


def _load_all_experts(args, tasks: list[str], bank: dict):
    # The complete bank has already passed the dependency-light preflight.
    # Build the large base model only after that check succeeds.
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
    sources = list(bank["sources"])
    identities = list(bank["expert_checkpoints"])
    for saved in sources:
        a_state = torch.load(saved / "lora_weights_A.pt", map_location="cpu", weights_only=True)
        b_state = torch.load(saved / "lora_weights_B.pt", map_location="cpu", weights_only=True)
        expert_bank.load_previous_expert(model, a_state, b_state)
    model.to(torch.device(args.device))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    return model, sources, identities


def build_cache(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    if args.split != "dev":
        raise ValueError("Conditional-regret supervision is locked to held-out dev")
    metric = "exact_match" if order_benchmark(order) == "long" else "rougeL"
    config_root = ROOT / f"data/t5_configs/gen_script_{order_benchmark(order)}_{order_tag(order)}_t5_configs"
    if not config_root.is_dir():
        raise FileNotFoundError(f"Task config root not found: {config_root}")

    bank = validate_expert_bank(args.expert_run_dir, tasks, order=order)
    print(
        f"[expert-bank-preflight] PASS: {len(tasks)} frozen LoRA experts; "
        f"fingerprint={bank['fingerprint']}",
        flush=True,
    )
    print("[regret-cache] loading T5 and the validated frozen expert bank...", flush=True)
    model, _expert_sources, expert_identities = _load_all_experts(args, tasks, bank)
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
    args.out.mkdir(parents=True, exist_ok=True)

    for task_idx, task in enumerate(tasks):
        random.seed(args.seed + task_idx)
        examples = load_cl_dataset(
            str(args.data_dir), str(config_root / task), args.split, max_num_instances=None
        )
        examples = examples[: args.max_examples] if args.max_examples > 0 else examples
        task_prefix = tasks[: task_idx + 1]
        payload = {
            "protocol": PROTOCOL,
            "order": order,
            "task": task,
            "round": task_idx + 1,
            "task_prefix": task_prefix,
            "split": args.split,
            "max_examples": args.max_examples,
            "n_examples": len(examples),
            "examples": examples_identity(examples),
            "expert_checkpoints": expert_identities[: task_idx + 1],
            "expert_bank_fingerprint": bank["fingerprint"],
            "model": {
                "name_or_path": args.model,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "bf16": args.bf16,
            },
            "generation": {
                "max_source_length": args.max_source_length,
                "max_target_length": args.max_target_length,
                "generation_max_length": args.generation_max_length,
                "num_beams": 1,
            },
            "decoded_metric": metric,
            "include_nll": args.include_nll,
        }
        payload["fingerprint"] = _fingerprint(payload)
        out_path = args.out / f"{task_idx + 1:02d}-{task}.npz"
        manifest_path = out_path.with_suffix(".manifest.json")
        if out_path.is_file() and manifest_path.is_file() and not args.overwrite:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("fingerprint") == payload["fingerprint"]:
                print(f"[regret-cache] {task_idx + 1:02d}/{len(tasks)} {task}: compatible, skip")
                continue
            raise RuntimeError(
                f"Existing regret cache has different provenance: {out_path}; "
                "use a new --out or --overwrite"
            )

        n = len(examples)
        decoded_losses = np.empty((n, task_idx + 1), dtype=np.float32)
        nll_losses = (
            np.empty((n, task_idx + 1), dtype=np.float32) if args.include_nll else None
        )
        loader = DataLoader(
            ListDataset(examples), batch_size=args.batch_size, shuffle=False, collate_fn=collator
        )
        print(
            f"[regret-cache] START {task_idx + 1:02d}/{len(tasks)} {task}: "
            f"examples={n}, experts={task_idx + 1}, batches={len(loader)}",
            flush=True,
        )
        offset = 0
        with torch.inference_mode():
            for batch_number, batch in enumerate(loader, 1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                batch_size = input_ids.shape[0]
                references = [
                    example["Instance"]["label"] for example in examples[offset : offset + batch_size]
                ]
                for expert_idx in range(task_idx + 1):
                    routing = expert_bank.one_hot_routing(
                        [expert_idx] * batch_size, len(tasks), device
                    )
                    expert_bank.set_routing_weights(model, routing)
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=args.generation_max_length,
                        num_beams=1,
                    )
                    predictions = _decode(generated, tokenizer)
                    decoded_losses[offset : offset + batch_size, expert_idx] = [
                        _decoded_loss(metric, prediction, reference)
                        for prediction, reference in zip(predictions, references)
                    ]
                    if nll_losses is not None:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                        token_loss = F.cross_entropy(
                            outputs.logits.float().reshape(-1, outputs.logits.shape[-1]),
                            labels.reshape(-1),
                            ignore_index=-100,
                            reduction="none",
                        ).reshape(labels.shape)
                        valid = labels.ne(-100)
                        per_example = (token_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
                        nll_losses[offset : offset + batch_size, expert_idx] = (
                            per_example.detach().cpu().numpy()
                        )
                offset += batch_size
                if batch_number == 1 or batch_number == len(loader) or batch_number % 10 == 0:
                    print(
                        f"[regret-cache] {task_idx + 1:02d}/{len(tasks)} {task}: "
                        f"batch {batch_number}/{len(loader)}, rows={offset}/{n}",
                        flush=True,
                    )
        expert_bank.set_routing_weights(model, None)

        arrays = {
            "decoded_losses": decoded_losses,
            "expert_task_ids": np.asarray(task_prefix),
            "example_indices": np.arange(n, dtype=np.int64),
            "source_task": np.asarray(task),
            "split": np.asarray(args.split),
        }
        if nll_losses is not None:
            arrays["nll_losses"] = nll_losses
        np.savez_compressed(out_path, **arrays)
        manifest_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[regret-cache] {task_idx + 1:02d}/{len(tasks)} {task}: "
            f"losses={decoded_losses.shape} -> {out_path}",
            flush=True,
        )

    ready = {
        "order": order,
        "expert_run_dir": str(args.expert_run_dir.resolve()),
        "out": str(args.out.resolve()),
        "split": "dev",
        "decoded_metric": metric,
        "max_examples_per_task": args.max_examples,
        "task_count": len(tasks),
        "expert_bank_fingerprint": bank["fingerprint"],
    }
    print("\n[regret-cache-ready] ===== READY-TO-COPY =====")
    print(json.dumps(ready, ensure_ascii=False, sort_keys=True))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order", required=True)
    ap.add_argument("--expert-run-dir", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=("dev",), default="dev")
    ap.add_argument("--max-examples", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--max-source-length", type=int, default=512)
    ap.add_argument("--max-target-length", type=int, default=50)
    ap.add_argument("--generation-max-length", type=int, default=50)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--include-nll", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    return ap


if __name__ == "__main__":
    build_cache(parser().parse_args())
