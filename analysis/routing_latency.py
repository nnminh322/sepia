#!/usr/bin/env python3
"""Experiment A8 — wall-clock breakdown: frozen-backbone ROUTING ENCODE pass vs
end-to-end GENERATION latency for the T5-Large SEPIA/T-BDPEN router.

This is a standalone timing harness. It touches NO training/routing code: it only
imports the same public helpers used by the real eval path in ``run_t5_sepia.py``
(``backbone.build_sepia_t5`` / ``backbone.frozen_embed`` / ``model.generate`` / ``TBDPENRouter.route``)
and wraps a ``time.perf_counter`` around each stage on real data/CL_Benchmark test data.

Routing-encode stage  == backbone.frozen_embed(...) [+ router.route(...) if --router_path]
                         — the exact extra frozen-encoder pass A8 wants to price.
Generation stage      == model.generate(input_ids, attention_mask,
                                         max_new_tokens=gen_max_len, num_beams=1)
                         — byte-identical call to run_t5_sepia.py:341.

Reported: total & per-batch ms for each stage, and routing-encode as a % of
generation latency and as a % of (routing+generation) end-to-end latency.

Nothing here is imported by the training/eval stack; running it changes no
existing artifact. Default behavior of every other script is unaffected.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

TIL_DIR = Path(__file__).resolve().parents[1]
if str(TIL_DIR) not in sys.path:
    sys.path.insert(0, str(TIL_DIR))

import src.sigroute.backbone.t5 as backbone  # noqa: E402
import src.sigroute.expert.bank as expert_bank  # noqa: E402
from src.sigroute.data.cl_datasets import ListDataset, Seq2SeqCollator, load_cl_dataset  # noqa: E402


def _load_expert(model, d):
    a = torch.load(os.path.join(d, "lora_weights_A.pt"), map_location="cpu", weights_only=True)
    b = torch.load(os.path.join(d, "lora_weights_B.pt"), map_location="cpu", weights_only=True)
    expert_bank.load_previous_expert(model, a, b)


def _sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name_or_path", default="google-t5/t5-large")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--task_config_dir", required=True,
                    help="e.g. <data>/SuperNI/<task>  (dir basename is the task name)")
    ap.add_argument("--previous_lora_path", default="",
                    help="comma-separated round dirs, chronological (each has lora_weights_A/B.pt)")
    ap.add_argument("--current_lora_path", required=True,
                    help="this round's saved_weights dir with the trained current expert")
    ap.add_argument("--router_path", default="",
                    help="optional dir with tbdpen_stats.npz; if given, router.route() is timed too")
    ap.add_argument("--router_d", type=int, default=1024, help="T5-Large frozen-encoder dim")
    ap.add_argument("--eval_bsz", type=int, default=8)
    ap.add_argument("--gen_max_len", type=int, default=50)
    ap.add_argument("--max_source_length", type=int, default=512)
    ap.add_argument("--max_target_length", type=int, default=50)
    ap.add_argument("--max_num_instances", type=int, default=200)
    ap.add_argument("--warmup_batches", type=int, default=2)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device
    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else None)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    tokenizer.model_max_length = int(1e9)

    prev_dirs = [p for p in args.previous_lora_path.split(",") if p.strip()]
    cur_task_id = len(prev_dirs)

    model, _ = backbone.build_sepia_t5(
        args.model_name_or_path, lora_r=4, lora_alpha=32, lora_dropout=0.0,
        cur_task_id=cur_task_id, torch_dtype=dtype, attach_encoder=True,
    )
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    for d in prev_dirs:
        _load_expert(model, d)
    _load_expert(model, args.current_lora_path)  # append current (frozen) expert
    n_experts = cur_task_id + 1
    model.to(device)
    model.eval()

    router = None
    if args.router_path:
        from src.sigroute.router.router import TBDPENRouter
        router = TBDPENRouter(d=args.router_d, device="cpu")
        router.load(args.router_path)

    examples = load_cl_dataset(args.data_dir, args.task_config_dir, "test",
                               max_num_instances=args.max_num_instances)
    collator = Seq2SeqCollator(tokenizer=tokenizer, model=model,
                               max_source_length=args.max_source_length,
                               max_target_length=args.max_target_length,
                               pad_to_multiple_of=8 if dtype is not None else None)
    loader = DataLoader(ListDataset(examples), batch_size=args.eval_bsz, collate_fn=collator)

    route_ms, gen_ms, n_samples, n_batches = 0.0, 0.0, 0, 0
    cur_idx = n_experts - 1
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            bsz = input_ids.shape[0]

            # ── routing-encode stage (the extra frozen-backbone pass) ──
            _sync(device); t0 = time.perf_counter()
            h = backbone.frozen_embed(model, input_ids, attention_mask).float().cpu().numpy()
            if router is not None:
                _ = router.route(h)
            _sync(device); t1 = time.perf_counter()

            # ── generation stage (routed to current expert) ──
            expert_bank.set_routing_weights(model, expert_bank.one_hot_routing([cur_idx] * bsz, n_experts, device))
            _sync(device); t2 = time.perf_counter()
            _ = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                               max_new_tokens=args.gen_max_len, num_beams=1)
            _sync(device); t3 = time.perf_counter()
            expert_bank.set_routing_weights(model, None)

            if bi < args.warmup_batches:
                continue
            route_ms += (t1 - t0) * 1e3
            gen_ms += (t3 - t2) * 1e3
            n_samples += bsz
            n_batches += 1

    if n_batches == 0:
        print("[A8] no timed batches (increase data or lower --warmup_batches)")
        return
    total = route_ms + gen_ms
    print(f"[A8] device={device} bsz={args.eval_bsz} gen_max_len={args.gen_max_len} "
          f"router_timed={'yes' if router is not None else 'no'}")
    print(f"[A8] timed batches={n_batches} samples={n_samples}")
    print(f"[A8] routing-encode : {route_ms:9.1f} ms total | {route_ms/n_samples:7.2f} ms/sample")
    print(f"[A8] generation     : {gen_ms:9.1f} ms total | {gen_ms/n_samples:7.2f} ms/sample")
    print(f"[A8] routing as % of generation      : {100.0*route_ms/max(gen_ms,1e-9):6.2f}%")
    print(f"[A8] routing as % of end-to-end total : {100.0*route_ms/max(total,1e-9):6.2f}%")


if __name__ == "__main__":
    main()
