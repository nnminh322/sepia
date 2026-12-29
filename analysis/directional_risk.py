#!/usr/bin/env python3
"""Directional-risk evaluator: conditional NLL on ACTUAL misroute events (Table 4).

Measures, for a finished SigRoute-T5 run, the paper's C_{u->t}:

    C_{u->t} = E[ NLL(f_t) - NLL(f_u) | U=u, routed->t ]

i.e. on exactly the test queries the FINAL router misroutes, teacher-forced
token-mean NLL of the gold target under the expert that RECEIVED the query
(f_t) minus under the oracle expert (f_u). No generation, no training —
2 forwards per event. Cells are split into the reclaimable LOWER triangle
(u earlier than t: old query -> newer expert, the only direction DR can act
on) vs the frozen UPPER triangle (built-in placebo direction).

Stage 1 (routing) needs <emb_dir>/<task>/test.npz (extract_embeddings_t5
--splits test). Stage 2 (NLL) needs the run's saved_weights for every round.

Usage (DR-on run, order 3):
  KMP_DUPLICATE_LIB_OK=TRUE python analysis/directional_risk.py \
      --run_dir outputs/logs_and_outputs/sigroute_t5l_long_order3_s42 \
      --model google-t5/t5-large \
      --data_dir data/CL_Benchmark \
      --task_config_dir data/t5_configs/gen_script_long_order3_t5_configs/wic \
      --emb_dir data/embeddings_t5/t5-large/Long_Sequence \
      --task_order yelp,amazon,mnli,cb,copa,qqp,rte,imdb,sst2,dbpedia,agnews,yahoo,multirc,boolq,wic \
      --lora_r 8 --device mps --out outputs/routing_dr/long_o3_s42_dron

The per-event NLLs are saved so a spliced DR-off branch can be scored on the
IDENTICAL event list later (router fit does not depend on the DR flag).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict, defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_TIL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TIL not in sys.path:
    sys.path.insert(0, _TIL)

from src.sigroute.expert.directed_teacher import DRConfig, DirectedReclaimController  # noqa: E402
from src.sigroute.router.router import TBDPENRouter  # noqa: E402
from src.sigroute.evaluation.directional_risk_events import (  # noqa: E402  (re-export: module surface unchanged)
    _confusion_from_routed,
    _distance_summary,
    _json_hash,
    _nearest_cosine_distances,
    event_set_hash,
    load_pinned_events,
    mean_ci95,
    routed_from_events,
    routing_assignments_hash,
    summarize_proxy_distance_rows,
)


EVENT_PROTOCOL = "directional-risk-v2"
_EVENT_ID_FIELDS = ("true_task", "routed_task", "sample_idx")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — route the full seen test set with the run's FINAL router
# ─────────────────────────────────────────────────────────────────────────────
def route_all(router: TBDPENRouter, emb_dir: str, task_order: List[str]) -> Dict[str, np.ndarray]:
    """task -> per-sample routed task-id (str array, aligned with test.json order)."""
    routed: Dict[str, np.ndarray] = OrderedDict()
    missing = []
    for t in task_order:
        p = os.path.join(emb_dir, t, "test.npz")
        if not os.path.exists(p):
            missing.append(p)
            continue
        H = np.asarray(np.load(p, allow_pickle=True)["embeddings"], dtype=np.float32)
        preds, _ = router.route(H)
        routed[t] = np.asarray([str(x) for x in np.asarray(preds).tolist()])
        acc = float((routed[t] == t).mean())
        print(f"[dr] routed {t}: n={len(H)} acc={acc:.4f}")
    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:5])
        remainder = f"\n  ... and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"Missing held-out test embeddings for {len(missing)}/{len(task_order)} tasks:\n"
            f"{preview}{remainder}\n"
            "Refusing to emit a partial routing report. Extract --splits test first."
        )
    return routed


def build_events(routed: Dict[str, np.ndarray], task_order: List[str]) -> List[dict]:
    idx_of = {t: i for i, t in enumerate(task_order)}
    events = []
    for u, preds in routed.items():
        for s, p in enumerate(preds):
            if p != u:
                events.append({
                    "true_task": u, "routed_task": str(p), "sample_idx": int(s),
                    "u_idx": idx_of[u], "t_idx": idx_of[str(p)],
                    "direction": "lower" if idx_of[str(p)] > idx_of[u] else "upper",
                })
                events[-1]["event_id"] = _json_hash(
                    [events[-1][field] for field in _EVENT_ID_FIELDS]
                )
    return events


def _load_round_router(
    run_dir: str, task_order: Sequence[str], round_idx: int, d: int, device: str
) -> TBDPENRouter:
    task = str(task_order[round_idx])
    saved_weights = os.path.join(
        run_dir, "outputs", f"{round_idx + 1}-{task}", "saved_weights"
    )
    stats_path = os.path.join(saved_weights, "tbdpen_stats.npz")
    if not os.path.isfile(stats_path):
        raise FileNotFoundError(f"missing round router for pair eligibility: {stats_path}")
    router = TBDPENRouter(d=d, device=device, deterministic_inference=True)
    router.load(saved_weights)
    return router


def _reconstruct_pretraining_router(
    run_dir: str,
    task_order: Sequence[str],
    round_idx: int,
    d: int,
    device: str,
    h_current: np.ndarray,
) -> TBDPENRouter:
    """State used by DR: round t-1 residual plus the new t signature."""
    if round_idx <= 0:
        raise ValueError("pre-training DR state exists only after the first task")
    router = _load_round_router(run_dir, task_order, round_idx - 1, d, device)
    expected_old = [str(task) for task in task_order[:round_idx]]
    if list(router.signatures) != expected_old:
        raise ValueError(
            f"round {round_idx} pre-state expected {expected_old}, "
            f"found {list(router.signatures)}"
        )
    # load() restores K/shrinkage/partition_mode/partition_seed, so add_task()
    # recreates the same signature fitted immediately before expert training.
    current = str(task_order[round_idx])
    router.add_task(current, np.asarray(h_current, dtype=np.float32))
    if list(router.signatures) != expected_old + [current]:
        raise RuntimeError(f"failed to reconstruct causal router prefix for {current}")
    return router


def analyze_pair_eligibility_and_proxy_distance(
    run_dir: str,
    emb_dir: str,
    task_order: Sequence[str],
    events: Sequence[dict],
    d: int,
    device: str,
    tau_g: float,
    proxy_distance: bool,
    competitive_threshold: float,
) -> Tuple[List[dict], List[dict]]:
    """Reconstruct exact DR pair gates, optionally checking the proxy assumption.

    The optional diagnostic compares actual old-task test examples misrouted
    u->t with current-task train examples assigned teacher u and satisfying the
    same score-competition threshold. No state is modified or persisted.
    """
    task_order = [str(task) for task in task_order]
    idx_of = {task: idx for idx, task in enumerate(task_order)}
    event_cells: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for event in events:
        if event["direction"] == "lower":
            event_cells[(str(event["true_task"]), str(event["routed_task"]))].append(event)

    pair_rows: List[dict] = []
    proxy_rows: List[dict] = []
    test_cache: Dict[str, np.ndarray] = {}
    for t_idx in range(1, len(task_order)):
        t = task_order[t_idx]
        train_path = os.path.join(emb_dir, t, "train.npz")
        if not os.path.isfile(train_path):
            raise FileNotFoundError(f"pair anatomy requires current train embeddings: {train_path}")
        h_current = np.asarray(
            np.load(train_path, allow_pickle=True)["embeddings"], dtype=np.float32
        )
        router = _reconstruct_pretraining_router(
            run_dir, task_order, t_idx, d, device, h_current
        )
        controller = DirectedReclaimController(
            router,
            list(task_order[:t_idx + 1]),
            t_idx,
            DRConfig(enabled=True, tau_g=float(tau_g), log=False),
        )
        for u in task_order[:t_idx]:
            pair_rows.append({
                "u": u,
                "t": t,
                "u_idx": idx_of[u],
                "t_idx": t_idx,
                "g_ut": float(controller.overlap.get(u, 0.0)),
                "eligible": bool(controller.active.get(u, False)),
            })

        if not proxy_distance:
            continue
        teacher_slot, b_prox = controller.assign_teacher(h_current)
        for u in task_order[:t_idx]:
            evs = event_cells.get((u, t), [])
            if not evs or not controller.active.get(u, False):
                continue
            if u not in test_cache:
                test_path = os.path.join(emb_dir, u, "test.npz")
                test_cache[u] = np.asarray(
                    np.load(test_path, allow_pickle=True)["embeddings"], dtype=np.float32
                )
            h_misroute = test_cache[u][[int(event["sample_idx"]) for event in evs]]
            assigned_mask = teacher_slot == idx_of[u]
            proxy_mask = assigned_mask & (b_prox >= float(competitive_threshold))
            distances = _nearest_cosine_distances(h_misroute, h_current[proxy_mask])
            random_distances = np.zeros(0, dtype=np.float32)
            if proxy_mask.any():
                rng = np.random.default_rng(int(_json_hash([u, t])[:16], 16))
                random_idx = rng.choice(len(h_current), size=int(proxy_mask.sum()), replace=False)
                random_distances = _nearest_cosine_distances(
                    h_misroute, h_current[random_idx]
                )
            proxy_summary = _distance_summary(distances)
            random_summary = _distance_summary(random_distances)
            row = {
                "u": u,
                "t": t,
                "N_actual_misroutes": int(len(h_misroute)),
                "N_current": int(len(h_current)),
                "N_assigned_proxy": int(assigned_mask.sum()),
                "N_competitive_proxy": int(proxy_mask.sum()),
                "competitive_threshold": float(competitive_threshold),
                "assigned_b_prox_mean": (
                    float(b_prox[assigned_mask].mean()) if assigned_mask.any() else None
                ),
                "nearest_proxy_cosine_distance": proxy_summary,
                "nearest_random_matched_cosine_distance": random_summary,
                "mean_distance_delta_proxy_minus_random": (
                    proxy_summary["mean"] - random_summary["mean"]
                    if proxy_summary is not None and random_summary is not None else None
                ),
            }
            proxy_rows.append(row)
    return pair_rows, proxy_rows


# ─────────────────────────────────────────────────────────────────────────────
# Validation — reconstruct round-N predictions from pred_cache via our routing
# ─────────────────────────────────────────────────────────────────────────────
def validate_against_run(run_dir: str, routed: Dict[str, np.ndarray], task_order: List[str],
                         final_round_dir: str) -> None:
    pred_file = os.path.join(final_round_dir, "predict_predictions.jsonl")
    cache_root = os.path.join(run_dir, "outputs", "pred_cache")
    if not (os.path.exists(pred_file) and os.path.isdir(cache_root)):
        print("[dr] validation skipped (no predict_predictions.jsonl / pred_cache)")
        return
    by_task: Dict[str, List[str]] = defaultdict(list)
    for line in open(pred_file, encoding="utf-8"):
        r = json.loads(line)
        by_task[r["Dataset"]].append(r["prediction"])
    idx_of = {t: i for i, t in enumerate(task_order)}
    agree = total = missing = 0
    for t, preds_run in by_task.items():
        if t not in routed or len(routed[t]) != len(preds_run):
            continue
        cache: Dict[int, List[str]] = {}
        for s, rt in enumerate(routed[t]):
            e = idx_of[str(rt)]
            if e not in cache:
                f = os.path.join(cache_root, t, f"expert_{e}.jsonl")
                cache[e] = ([json.loads(l)["prediction"] for l in open(f, encoding="utf-8")]
                            if os.path.exists(f) else [])
            if s < len(cache[e]):
                total += 1
                agree += int(cache[e][s] == preds_run[s])
            else:
                missing += 1
    rate = agree / total if total else float("nan")
    print(f"[dr] routing validation vs run predictions: agree={agree}/{total} "
          f"({rate:.4%}), cache-missing={missing}")
    if total and rate < 0.995:
        print("[dr] WARNING: offline routing deviates from the run's routing — "
              "check embedding formatting/split alignment before trusting C-cells.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — teacher-forced per-sample token-mean NLL under a chosen expert
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def nll_under_expert(model, collator, examples: List[dict], expert_idx: int,
                     n_experts: int, device, batch_size: int) -> np.ndarray:
    import src.sigroute.expert.bank as expert_bank
    from src.sigroute.data.cl_datasets import ListDataset
    from torch.utils.data import DataLoader

    model.eval()
    loader = DataLoader(ListDataset(examples), batch_size=batch_size, collate_fn=collator)
    out: List[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        bsz = input_ids.shape[0]
        expert_bank.set_routing_weights(model, expert_bank.one_hot_routing([expert_idx] * bsz, n_experts, device))
        logits = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).logits
        lsm = F.log_softmax(logits.float(), dim=-1)
        safe = labels.clone()
        safe[safe == -100] = 0
        tok_nll = -lsm.gather(-1, safe.unsqueeze(-1)).squeeze(-1)      # (B, L)
        mask = (labels != -100).float()
        per_sample = (tok_nll * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
        out.append(per_sample.cpu().numpy())
    expert_bank.set_routing_weights(model, None)
    return np.concatenate(out) if out else np.zeros(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="outputs/logs_and_outputs/<run_name>")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--task_config_dir", required=True,
                    help="FINAL round's task config dir (its test list is cumulative)")
    ap.add_argument("--emb_dir", required=True, help="<root>/<model_short>/<benchmark>")
    ap.add_argument("--task_order", "--tasks", dest="task_order", required=True,
                    help="comma-separated arrival order (alias: --tasks)")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=32)
    ap.add_argument("--max_source_length", type=int, default=512)
    ap.add_argument("--max_target_length", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--routing_only", action="store_true",
                    help="stop after events.json (no model download / NLL forwards)")
    ap.add_argument(
        "--events-from", "--events_from", dest="events_from",
        help="score the exact misroute identities in this events.json (or its directory)",
    )
    ap.add_argument(
        "--require-routing-invariance", action="store_true",
        help="with --events-from, fail unless the current router reproduces every assignment",
    )
    ap.add_argument(
        "--dr_tau_g", type=float,
        help="opt in to exact round-specific (u,t) DR eligibility reconstruction",
    )
    ap.add_argument(
        "--proxy_distance", action="store_true",
        help="with --dr_tau_g, compare current competitive proxies to actual old-task misroutes",
    )
    ap.add_argument("--proxy_competitive_threshold", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.require_routing_invariance and not args.events_from:
        ap.error("--require-routing-invariance requires --events-from")
    if args.proxy_distance and args.dr_tau_g is None:
        ap.error("--proxy_distance requires --dr_tau_g")

    task_order = [t.strip() for t in args.task_order.split(",") if t.strip()]
    T = len(task_order)
    final_round_dir = os.path.join(args.run_dir, "outputs", f"{T}-{task_order[-1]}")
    sw = os.path.join(final_round_dir, "saved_weights")
    os.makedirs(args.out, exist_ok=True)

    # ── Stage 1: routing + events ──
    probe = np.load(os.path.join(args.emb_dir, task_order[0], "test.npz"), allow_pickle=True)
    d = int(np.asarray(probe["embeddings"]).shape[1])
    # Checkpoints do not persist deterministic_inference.  Re-enable it for
    # offline evaluation so Dropout in the residual scorer is never active.
    router = TBDPENRouter(d=d, device=args.device, deterministic_inference=True)
    router.load(sw)
    if not router.signatures:
        raise SystemExit(f"router loaded from {sw} but has 0 signatures")
    current_routed = route_all(router, args.emb_dir, task_order)
    current_events = build_events(current_routed, task_order)
    idx_of = {t: i for i, t in enumerate(task_order)}
    current_n_per_task = {t: int(len(v)) for t, v in current_routed.items()}
    current_routing_hash = routing_assignments_hash(current_routed, task_order)
    source_payload = None
    if args.events_from:
        events, _, n_per_task, source_payload = load_pinned_events(
            args.events_from,
            expected_task_order=task_order,
            expected_n_per_task=current_n_per_task,
        )
        recorded_event_hash = source_payload.get("metadata", {}).get("event_hash")
        if recorded_event_hash not in (None, event_set_hash(events)):
            raise SystemExit(f"event hash mismatch in {args.events_from}")
        pinned_routed = routed_from_events(events, task_order, n_per_task)
        pinned_routing_hash = routing_assignments_hash(pinned_routed, task_order)
        routing_invariant = pinned_routing_hash == current_routing_hash
        print(
            f"[dr] pinned {len(events)} events from {args.events_from} | "
            f"router-invariant={routing_invariant}"
        )
        if args.require_routing_invariance and not routing_invariant:
            raise SystemExit(
                "current router assignments differ from --events-from; refusing matched comparison"
            )
    else:
        events = current_events
        n_per_task = current_n_per_task
        pinned_routed = current_routed
        pinned_routing_hash = current_routing_hash
        routing_invariant = None

    conf = _confusion_from_routed(pinned_routed, task_order)
    metadata = {
        "protocol": EVENT_PROTOCOL,
        "events_from": os.path.abspath(args.events_from) if args.events_from else None,
        "event_hash": event_set_hash(events),
        "current_event_hash": event_set_hash(current_events),
        "routing_hash": pinned_routing_hash,
        "current_router_routing_hash": current_routing_hash,
        "routing_invariant_to_source": routing_invariant,
    }

    pair_rows: List[dict] = []
    proxy_rows: List[dict] = []
    if args.dr_tau_g is not None:
        pair_rows, proxy_rows = analyze_pair_eligibility_and_proxy_distance(
            args.run_dir,
            args.emb_dir,
            task_order,
            events,
            d,
            args.device,
            args.dr_tau_g,
            args.proxy_distance,
            args.proxy_competitive_threshold,
        )
        pair_map = {(row["u"], row["t"]): row for row in pair_rows}
        for event in events:
            pair = pair_map.get((event["true_task"], event["routed_task"]))
            event["dr_pair_eligible"] = bool(pair["eligible"]) if pair is not None else None
            event["dr_pair_overlap"] = float(pair["g_ut"]) if pair is not None else None
        metadata["dr_tau_g"] = float(args.dr_tau_g)
        metadata["pair_anatomy_router_state"] = (
            "round_t_minus_1_residual_plus_current_signature"
        )
        metadata["pair_eligibility_hash"] = _json_hash(pair_rows)
        source_pair_hash = (source_payload or {}).get("metadata", {}).get(
            "pair_eligibility_hash"
        )
        metadata["pair_eligibility_invariant_to_source"] = (
            metadata["pair_eligibility_hash"] == source_pair_hash
            if source_pair_hash is not None else None
        )
        if (args.require_routing_invariance and source_pair_hash is not None
                and not metadata["pair_eligibility_invariant_to_source"]):
            raise SystemExit("round-specific DR pair eligibility differs from --events-from")

    n_lower = sum(1 for e in events if e["direction"] == "lower")
    print(f"[dr] events: {len(events)} total | lower(reclaimable)={n_lower} "
          f"upper(frozen)={len(events) - n_lower}")
    events_payload = {
        "task_order": task_order,
        "n_per_task": n_per_task,
        "confusion": conf.tolist(),
        "metadata": metadata,
        "pair_eligibility": pair_rows,
        "events": events,
    }
    with open(os.path.join(args.out, "events.json"), "w") as f:
        json.dump(events_payload, f, indent=2)
    proxy_summary = None
    if args.proxy_distance:
        proxy_summary = summarize_proxy_distance_rows(proxy_rows)
        with open(os.path.join(args.out, "proxy_distance.json"), "w") as f:
            json.dump({
                "metadata": metadata,
                "summary": proxy_summary,
                "pairs": proxy_rows,
            }, f, indent=2)
        print(f"[dr] proxy-distance: wrote {args.out}/proxy_distance.json")
    validate_against_run(args.run_dir, current_routed, task_order, final_round_dir)
    if args.routing_only:
        print(f"[dr] routing-only: wrote {args.out}/events.json")
        if proxy_summary is not None:
            print("[dr-proxy-ready] ===== READY-TO-COPY =====")
            print(json.dumps(proxy_summary, indent=2))
        return

    # ── Stage 2: NLL under routed vs oracle expert ──
    import src.sigroute.backbone.t5 as backbone
    import src.sigroute.expert.bank as expert_bank
    from src.sigroute.data.cl_datasets import Seq2SeqCollator, load_cl_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.model_max_length = int(1e9)
    model, _ = backbone.build_sepia_t5(args.model, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                                       lora_dropout=0.0, cur_task_id=T - 1, attach_encoder=False)
    for i, t in enumerate(task_order):
        swd = os.path.join(args.run_dir, "outputs", f"{i + 1}-{t}", "saved_weights")
        a = torch.load(os.path.join(swd, "lora_weights_A.pt"), map_location="cpu", weights_only=True)
        b = torch.load(os.path.join(swd, "lora_weights_B.pt"), map_location="cpu", weights_only=True)
        expert_bank.load_previous_expert(model, a, b)
    model.to(args.device)
    print(f"[dr] model ready on {args.device}: {T} experts loaded")

    collator = Seq2SeqCollator(tokenizer=tokenizer, model=model,
                               max_source_length=args.max_source_length,
                               max_target_length=args.max_target_length)
    all_examples = load_cl_dataset(args.data_dir, args.task_config_dir, "test", max_num_instances=None)
    ex_by_task: Dict[str, List[dict]] = defaultdict(list)
    for ex in all_examples:
        ex_by_task[ex["Dataset"]].append(ex)

    cells = defaultdict(list)
    for e in events:
        cells[(e["true_task"], e["routed_task"])].append(e)
    for (u, t), evs in sorted(cells.items(), key=lambda kv: -len(kv[1])):
        exs = [ex_by_task[u][e["sample_idx"]] for e in evs]
        nll_t = nll_under_expert(model, collator, exs, idx_of[t], T, args.device, args.batch_size)
        nll_u = nll_under_expert(model, collator, exs, idx_of[u], T, args.device, args.batch_size)
        for e, a_, b_ in zip(evs, nll_t, nll_u):
            e["nll_routed"], e["nll_oracle"] = float(a_), float(b_)
            e["C_delta"] = float(a_ - b_)
        print(f"[dr] cell {u}->{t}: N={len(evs)} C=({np.mean(nll_t - nll_u):+.4f})")

    # ── aggregate ──
    cmat = []
    for (u, t), evs in cells.items():
        dn = np.asarray([e["C_delta"] for e in evs])
        cmat.append({
            "u": u, "t": t, "direction": evs[0]["direction"], "N": len(evs),
            "dr_pair_eligible": evs[0].get("dr_pair_eligible"),
            "dr_pair_overlap": evs[0].get("dr_pair_overlap"),
            "P_u_to_t": len(evs) / max(n_per_task.get(u, 1), 1),
            "C_mean": float(dn.mean()),
            "C_se": float(dn.std(ddof=1) / np.sqrt(len(dn))) if len(dn) > 1 else None,
            "nll_routed_mean": float(np.mean([e["nll_routed"] for e in evs])),
            "nll_oracle_mean": float(np.mean([e["nll_oracle"] for e in evs])),
        })
    lower = [c for c in cmat if c["direction"] == "lower"]
    upper = [c for c in cmat if c["direction"] == "upper"]
    eligible_lower_events = [
        event for event in events
        if event["direction"] == "lower" and event.get("dr_pair_eligible") is True
    ]

    def _wmean(cs):
        n = sum(c["N"] for c in cs)
        return (sum(c["C_mean"] * c["N"] for c in cs) / n) if n else None

    eligible_stats = mean_ci95([e["C_delta"] for e in eligible_lower_events])
    summary = {
        "run_dir": args.run_dir, "n_events": len(events),
        "lower_events": int(sum(c["N"] for c in lower)),
        "upper_events": int(sum(c["N"] for c in upper)),
        "C_lower_weighted": _wmean(lower), "C_upper_weighted": _wmean(upper),
        "eligible_lower_events": eligible_stats["N"],
        "C_lower_eligible_weighted": eligible_stats["mean"],
        "C_lower_eligible_se": eligible_stats["se"],
        "C_lower_eligible_ci95": eligible_stats["ci95"],
        "event_hash": metadata["event_hash"],
        "routing_hash": metadata["routing_hash"],
        "routing_invariant_to_source": metadata["routing_invariant_to_source"],
    }
    events_payload["events"] = events
    with open(os.path.join(args.out, "events.json"), "w") as f:
        json.dump(events_payload, f, indent=2)
    with open(os.path.join(args.out, "c_matrix.json"), "w") as f:
        json.dump({"metadata": metadata, "summary": summary,
                   "cells": sorted(cmat, key=lambda c: (c["direction"], -c["N"]))}, f, indent=2)
    print("[dr] ===== summary =====")
    print(json.dumps(summary, indent=2))
    print(f"[dr] wrote {args.out}/c_matrix.json")
    if proxy_summary is not None:
        print("[dr-proxy-ready] ===== READY-TO-COPY =====")
        print(json.dumps(proxy_summary, indent=2))
    else:
        print("[dr-ready] ===== READY-TO-COPY =====")
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
