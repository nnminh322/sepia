#!/usr/bin/env python3
"""DR gate distribution: empirical distribution of c (=b_prox), kappa, and c*kappa
at a given continual-learning stage.

Offline GPU teacher-forward script mirroring dr_verdict.py's established pattern
(router-load + frozen-expert-bank-load + one-hot teacher-forward), but instead of
scoring restricted-vocab accuracy it dumps the raw distribution of the three
scalars that gate the Directed-Reclaimability (DR, SigRoute §3.4.2) loss term:

  * c       = b_prox(x)  — router-margin proximity of the assigned old teacher u*
              to the current expert t (sigmoid(R(z,u*) - R(z,t))).
  * kappa   = per-token geometric-mean teacher probability on the gold answer
              (kappa_from_token_logprobs), computed from a no-grad teacher-forward
              under a one-hot routing that sends each sample to its assigned
              teacher expert u*.
  * product = c * kappa — exactly the multiplier used by directed_reclaim_term
              (before eta and the token-level KL).

Only samples with an assigned teacher (teacher_slot >= 0, i.e. at least one old
task passed the tau_g overlap gate and was selected as argmax-proximal) are
included in the c / kappa / product distributions; n_total vs n_valid records
how much of the current task's train set that gate discards.

Usage (single stage):
  python dr_gate_dist.py --root <container> --order order4 --stage 14 \
      --model /kaggle/input/.../t5-large --run sigroute_t5l_long_order4_s42 \
      --tau_g 0.8 --kappa_floor 0.0 --device cuda --batch 48 --nbins 20 \
      --out outputs/results/dr_gate_dist_o4_stage14.json

Paths under --root follow the CURRENT layout (runs under outputs/, frozen
inputs under data/); each one is individually overridable with --run_dir,
--emb_dir, --data_dir and --t5_configs for a container that is laid out
differently (a GPU-machine artifact dump, for instance).

Sweep --stage across 1..T-1 (one process per stage; run_dir stays the same) for
the full per-stage figure.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _stats_block(x: np.ndarray, nbins: int) -> dict:
    """mean/std/frac_near_zero/quantiles/histogram over [0, 1] for one gate scalar."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {
            "n": 0, "mean": None, "std": None, "frac_near_zero": None,
            "quantiles": {}, "histogram": {"bin_edges": [], "counts": []},
        }
    quantiles = {str(q): float(np.quantile(x, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    counts, edges = np.histogram(x, bins=nbins, range=(0.0, 1.0))
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "frac_near_zero": float(np.mean(x < 1e-3)),
        "quantiles": quantiles,
        "histogram": {"bin_edges": edges.tolist(), "counts": counts.tolist()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--order", required=True,
                     choices=["order3", "order4", "superni_order1", "superni_order2"],
                     help="order3/order4 = Long Sequence; superni_order1/2 = SuperNI")
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", type=int, required=True,
                     help="arrival idx t (0-indexed) of the task being trained; "
                          "needs >=1 earlier task, so 1 <= stage <= T-1")
    ap.add_argument("--run", default=None,
                     help="run dir name under <root>/outputs/logs_and_outputs; "
                          "default sigroute_t5l_long_<order>_s42")
    # Refactor leftover: these four used to be derived from --root with the
    # PRE-refactor names (<root>/logs_and_outputs, <root>/embeddings_t5,
    # <root>/CL_Benchmark, <root>/t5_configs), none of which resolve any more.
    # Defaults now follow the current layout and every one is overridable.
    ap.add_argument("--run_dir", default=None,
                     help="finished run dir; default <root>/outputs/logs_and_outputs/<run>")
    ap.add_argument("--emb_dir", default=None,
                     help="benchmark-level embedding dir holding <task>/train.npz; "
                          "default <root>/data/embeddings_t5/t5-large/<benchmark>")
    ap.add_argument("--data_dir", default=None,
                     help="CL_Benchmark root; default <root>/data/CL_Benchmark")
    ap.add_argument("--t5_configs", default=None,
                     help="t5_configs root; default <root>/data/t5_configs")
    ap.add_argument("--tau_g", type=float, default=0.8)
    ap.add_argument("--kappa_floor", type=float, default=0.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--nbins", type=int, default=20)
    ap.add_argument("--max_source_length", type=int, default=512)
    ap.add_argument("--max_target_length", type=int, default=128,
                     help="match training truncation; T5 paper uses 50 (pass 50 for SuperNI)")
    ap.add_argument("--lora_r", type=int, default=None,
                     help="LoRA rank of the expert bank; default 8 for Long, 4 for SuperNI")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, a.root)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    import torch.nn.functional as F
    from transformers import AutoTokenizer

    import src.sigroute.backbone.t5 as backbone
    import src.sigroute.expert.bank as expert_bank
    from src.sigroute.expert.directed_teacher import (
        DirectedReclaimController,
        DRConfig,
        kappa_from_token_logprobs,
    )
    from src.sigroute.router.router import TBDPENRouter
    from src.sigroute.data.cl_datasets import Seq2SeqCollator, load_cl_dataset
    from src.sigroute.ablation.config import ORDERS, normalize_order

    tag = a.order
    norm = normalize_order(tag)                       # long_order4 / superni_order1
    is_superni = norm.startswith("superni")
    bench = "SuperNI" if is_superni else "Long_Sequence"
    lora_r = a.lora_r if a.lora_r is not None else (4 if is_superni else 8)
    TASKS = list(ORDERS[norm])
    T = len(TASKS)
    if not (1 <= a.stage <= T - 1):
        raise SystemExit(f"--stage must be in [1, {T - 1}] (need >=1 earlier task); got {a.stage}")
    t = a.stage
    task_t = TASKS[t]

    run = a.run or f"sigroute_t5l_{norm}_s42"
    # was <root>/logs_and_outputs/<run> and <root>/embeddings_t5/... — the
    # refactor moved runs under outputs/ and the frozen embeddings under data/.
    run_dir = a.run_dir or f"{a.root}/outputs/logs_and_outputs/{run}"
    stage_dir = f"{run_dir}/outputs/{t + 1}-{task_t}"
    EMB = a.emb_dir or f"{a.root}/data/embeddings_t5/t5-large/{bench}"

    # ── router snapshot at the end of stage t (already includes task_t's own
    # causal signature, appended before training started — see
    # T5SepiaTrainer._init_geometry_topology) ──
    d = int(np.load(f"{EMB}/{TASKS[0]}/train.npz", allow_pickle=True)["embeddings"].shape[1])
    router = TBDPENRouter(d=d)
    router.load(f"{stage_dir}/saved_weights")

    cfg = DRConfig(enabled=True, tau_g=a.tau_g, kappa_floor=a.kappa_floor)
    ctrl = DirectedReclaimController(router, TASKS[: t + 1], t, cfg)

    # ── task_t train embeddings + train examples aligned to the SAME row order
    # (extract_embeddings_t5.py embeds data["Instances"] in file order with no
    # truncation by default; load_cl_dataset(..., max_num_instances=None) over
    # task_t's own single-task config folder preserves that identical order) ──
    H = np.load(f"{EMB}/{task_t}/train.npz", allow_pickle=True)["embeddings"].astype(np.float32)
    # was <root>/t5_configs and <root>/CL_Benchmark — both moved under data/.
    t5_configs = a.t5_configs or f"{a.root}/data/t5_configs"
    data_dir = a.data_dir or f"{a.root}/data/CL_Benchmark"
    task_cfg_dir = f"{t5_configs}/gen_script_{norm}_t5_configs/{task_t}"
    examples = load_cl_dataset(data_dir, task_cfg_dir, "train", max_num_instances=None)
    examples = [ex for ex in examples if ex["Dataset"] == task_t]
    if len(examples) != len(H):
        raise SystemExit(
            f"[dr_gate_dist] embedding/example count mismatch for {task_t}: "
            f"H has {len(H)} rows, loaded {len(examples)} train examples "
            "(check --root paths / cached train.npz vs current data/CL_Benchmark)."
        )

    teacher_slot, b_prox = ctrl.assign_teacher(H)
    n_total = int(H.shape[0])
    if not ctrl.any_active:
        print(f"[dr_gate_dist] stage={t} task={task_t}: no active old pairs "
              f"(tau_g={a.tau_g}) — all gates closed.")

    # ── frozen expert bank TASKS[0..t] (n_experts = t+1, arrival-indexed,
    # matches T5SepiaTrainer._directed_reclaim_loss's n_experts = cur_task_id+1);
    # mirrors dr_verdict.py's restricted_acc expert-loading loop ──
    model, _ = backbone.build_sepia_t5(
        a.model, lora_r=lora_r, lora_alpha=32, lora_dropout=0.0,
        cur_task_id=t, attach_encoder=False,
    )
    for i in range(t + 1):
        ti = TASKS[i]
        swd = f"{run_dir}/outputs/{i + 1}-{ti}/saved_weights"
        A = torch.load(f"{swd}/lora_weights_A.pt", map_location="cpu", weights_only=True)
        B = torch.load(f"{swd}/lora_weights_B.pt", map_location="cpu", weights_only=True)
        expert_bank.load_previous_expert(model, A, B)
    model.to(a.device).eval()
    n_experts = t + 1

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.model_max_length = int(1e9)
    # max_source/target_length mirror run_t5_sepia.py's training-time collator
    # defaults (not dr_verdict's short eval-generation lengths), since kappa is
    # a training-time quantity computed over train-split targets.
    coll = Seq2SeqCollator(tokenizer=tok, model=model, max_source_length=a.max_source_length, max_target_length=a.max_target_length)

    @torch.no_grad()
    def teacher_kappa(exs, slots) -> np.ndarray:
        onehot = expert_bank.one_hot_routing([int(s) for s in slots], n_experts, a.device)
        expert_bank.set_routing_weights(model, onehot)
        b = coll(exs)
        labels = b["labels"].to(a.device)
        logits = model(
            input_ids=b["input_ids"].to(a.device),
            attention_mask=b["attention_mask"].to(a.device),
            labels=labels,
        ).logits
        expert_bank.set_routing_weights(model, None)
        # T5: labels are aligned with logits (no causal shift) — matches
        # T5SepiaTrainer._directed_reclaim_loss exactly.
        teacher_logp = F.log_softmax(logits.float(), dim=-1)
        safe = labels.clamp_min(0)
        gold_logp = teacher_logp.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
        mask = labels.ne(-100)
        return kappa_from_token_logprobs(gold_logp, mask).cpu().numpy()

    kappa = np.zeros(n_total, dtype=np.float64)
    for s0 in range(0, n_total, a.batch):
        sl = slice(s0, s0 + a.batch)
        kappa[sl] = teacher_kappa(examples[sl], teacher_slot[sl])

    del model
    if a.device == "cuda":
        torch.cuda.empty_cache()

    valid = teacher_slot >= 0
    c_v = b_prox.astype(np.float64)[valid]
    kappa_v = kappa[valid]
    product_v = c_v * kappa_v

    out = {
        "order": tag, "run": run, "stage": t, "task": task_t,
        "tau_g": a.tau_g, "kappa_floor": a.kappa_floor,
        "n_total": n_total, "n_valid": int(valid.sum()),
        "c": _stats_block(c_v, a.nbins),
        "kappa": _stats_block(kappa_v, a.nbins),
        "product": _stats_block(product_v, a.nbins),
    }
    out_dir = os.path.dirname(a.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[dr_gate_dist] stage={t} task={task_t}: n_total={n_total} "
          f"n_valid={int(valid.sum())} -> {a.out}")


if __name__ == "__main__":
    main()
