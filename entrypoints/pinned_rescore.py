#!/usr/bin/env python3
"""Pinned on/off re-score: chấm CẢ HAI nhánh trên CÙNG một event list.

Sửa rò rỉ: analysis/directional_risk.py route lại mỗi lần → test.npz jitter làm event
sát biên flip → on/off chấm trên 2 tập khác nhau. Ở đây event lấy CỐ ĐỊNH từ
<dron>/events.json, rồi nll_routed / nll_oracle được tính lại cho cả on và off
trên đúng tập đó. Chạy như SUBPROCESS (kernel Kaggle bị pip làm hỏng numpy).

Usage:
  python pinned_rescore.py --root <container> --order order3 \
      --model /kaggle/input/datasets/natmin322/t5-large --out pinned_o3.json
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _event_key(event):
    return str(event["true_task"]), str(event["routed_task"]), int(event["sample_idx"])


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"N": 0, "mean": None, "se": None, "ci95": None}
    mean = float(values.mean())
    if len(values) == 1:
        return {"N": 1, "mean": mean, "se": None, "ci95": None}
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    return {"N": int(len(values)), "mean": mean, "se": se,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


def _event_cost(event):
    if "C_delta" in event:
        return float(event["C_delta"])
    if "nll_routed" not in event or "nll_oracle" not in event:
        raise ValueError("events.json is routing-only; run NLL scoring before comparison")
    return float(event["nll_routed"]) - float(event["nll_oracle"])


def compare_scored_event_files(reference_path, control_path, reference_label, control_label):
    """Compare two analyzer outputs already scored on pinned event identities."""
    with open(reference_path, encoding="utf-8") as handle:
        reference = json.load(handle)
    with open(control_path, encoding="utf-8") as handle:
        control = json.load(handle)
    if reference.get("task_order") != control.get("task_order"):
        raise ValueError("reference/control task_order mismatch")
    ref_events = {_event_key(event): event for event in reference["events"]}
    ctl_events = {_event_key(event): event for event in control["events"]}
    if len(ref_events) != len(reference["events"]) or len(ctl_events) != len(control["events"]):
        raise ValueError("duplicate event identity")
    if set(ref_events) != set(ctl_events):
        raise ValueError("reference/control event identities differ")

    def exact_pairs(payload):
        return {
            (str(row["u"]), str(row["t"])): bool(row.get("eligible", False))
            for row in payload.get("pair_eligibility", [])
        }

    pair_map = exact_pairs(reference)
    control_pairs = exact_pairs(control)
    if bool(pair_map) != bool(control_pairs):
        raise ValueError("reference/control pair eligibility provenance differs")
    if pair_map and control_pairs and pair_map != control_pairs:
        raise ValueError("reference/control exact pair eligibility differs")
    control_meta = control.get("metadata", {})
    if control_meta.get("routing_invariant_to_source") is False:
        raise ValueError("control router is not invariant to its pinned reference")
    if control_meta.get("pair_eligibility_invariant_to_source") is False:
        raise ValueError("control pair eligibility is not invariant to its pinned reference")
    rows = []
    for key in sorted(ref_events):
        ref, ctl = ref_events[key], ctl_events[key]
        eligible = pair_map.get((key[0], key[1]), ref.get("dr_pair_eligible"))
        c_ref, c_ctl = _event_cost(ref), _event_cost(ctl)
        rows.append({
            "event_id": ref.get("event_id"), "u": key[0], "t": key[1],
            "sample_idx": key[2], "direction": ref["direction"],
            "dr_pair_eligible": eligible,
            "C_reference": c_ref, "C_control": c_ctl,
            "delta_C_reference_minus_control": c_ref - c_ctl,
        })

    def summarize(selected):
        ref_stats = _stats([row["C_reference"] for row in selected])
        ctl_stats = _stats([row["C_control"] for row in selected])
        delta = _stats([row["delta_C_reference_minus_control"] for row in selected])
        rho = (1.0 - ref_stats["mean"] / ctl_stats["mean"]
               if ref_stats["mean"] is not None and ctl_stats["mean"] not in (None, 0.0)
               else None)
        return {"reference": ref_stats, "control": ctl_stats,
                "paired_delta": delta, "rho": rho}

    lower = [row for row in rows if row["direction"] == "lower"]
    eligible = [row for row in lower if row["dr_pair_eligible"] is True]
    cells = []
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[(row["u"], row["t"])].append(row)
    for (u, t), selected in sorted(by_cell.items()):
        cell = summarize(selected)
        cells.append({"u": u, "t": t, "direction": selected[0]["direction"],
                      "N": len(selected),
                      "dr_pair_eligible": selected[0]["dr_pair_eligible"], **cell})
    return {
        "reference_label": reference_label, "control_label": control_label,
        "reference_events": os.path.abspath(reference_path),
        "control_events": os.path.abspath(control_path),
        "n_events": len(rows), "exact_pair_eligibility": bool(pair_map),
        "lower_paired": summarize(lower),
        "eligible_lower_paired": summarize(eligible),
        "cells": cells, "events": rows,
    }


def _comparison_ready_record(result):
    """Compact paired statistics intended for direct notebook copy/paste."""

    return {
        "reference": result["reference_label"],
        "control": result["control_label"],
        "n_events": result["n_events"],
        "all_lower": result["lower_paired"],
        "dr_eligible_lower": result["eligible_lower_paired"],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="container: .../real_t5_orderN/sepia")
    ap.add_argument("--order", choices=["order3", "order4"])
    ap.add_argument("--model")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument(
        "--events-from", "--events_from", dest="events_from",
        help="events.json to pin (default: outputs/routing_dr/<order>_dron/events.json)",
    )
    ap.add_argument("--reference-events", help="scored analyzer events.json for Full/reference")
    ap.add_argument("--control-events", help="scored analyzer events.json for Off/KD/control")
    ap.add_argument("--reference-label", default="Full")
    ap.add_argument("--control-label", default="Control")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.reference_events or args.control_events:
        if not (args.reference_events and args.control_events):
            ap.error("--reference-events and --control-events are required together")
        result = compare_scored_event_files(
            args.reference_events, args.control_events,
            args.reference_label, args.control_label,
        )
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)
        print(f"[pin] compared {result['n_events']} pinned events -> {args.out}")
        print("[pin-ready] ===== READY-TO-COPY =====")
        print(json.dumps(_comparison_ready_record(result), indent=2))
        return
    if not (args.root and args.order and args.model):
        ap.error("legacy model re-score requires --root, --order, and --model")

    sys.path.insert(0, args.root)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    import src.sigroute.backbone.t5 as backbone
    import src.sigroute.expert.bank as expert_bank
    from analysis.directional_risk import (
        event_set_hash,
        load_pinned_events,
        mean_ci95,
        nll_under_expert,
    )
    from src.sigroute.data.cl_datasets import load_cl_dataset, Seq2SeqCollator
    from transformers import AutoTokenizer

    ORDERS = {
        "order3": ("yelp,amazon,mnli,cb,copa,qqp,rte,imdb,sst2,dbpedia,agnews,yahoo,multirc,boolq,wic", "wic"),
        "order4": ("mnli,cb,wic,copa,qqp,boolq,rte,imdb,yelp,amazon,sst2,dbpedia,agnews,multirc,yahoo", "yahoo"),
    }
    GATED = {
        "order3": {"amazon", "cb", "qqp", "rte", "imdb", "dbpedia", "agnews", "yahoo", "multirc", "boolq"},
        "order4": {"cb", "qqp", "boolq", "rte", "yelp", "amazon", "dbpedia", "agnews", "multirc", "yahoo"},
    }
    tasks_csv, last = ORDERS[args.order]
    TASKS = tasks_csv.split(",")
    idx_of = {t: i for i, t in enumerate(TASKS)}
    T = len(TASKS)
    tag = args.order
    RUNS = {
        # was <root>/logs_and_outputs/...; run logs were moved under outputs/
        "on":  f"{args.root}/outputs/logs_and_outputs/sigroute_t5l_long_{tag}_s42",
        "off": f"{args.root}/outputs/logs_and_outputs/sigroute_t5l_long_{tag}_s42_droff",
    }
    # ── event list CỐ ĐỊNH từ nhánh ON ──
    # was <root>/routing_dr/...; moved under outputs/ alongside the other run artifacts
    ev_path = args.events_from or f"{args.root}/outputs/routing_dr/{tag}_dron/events.json"
    events, _, _, event_payload = load_pinned_events(
        ev_path, expected_task_order=TASKS
    )
    raw_annotations = {
        (str(event["true_task"]), str(event["routed_task"]), int(event["sample_idx"])): event
        for event in event_payload["events"]
    }
    for event in events:
        source = raw_annotations[(event["true_task"], event["routed_task"], event["sample_idx"])]
        if "dr_pair_eligible" in source:
            event["dr_pair_eligible"] = source["dr_pair_eligible"]
        if "dr_pair_overlap" in source:
            event["dr_pair_overlap"] = source["dr_pair_overlap"]
    source_hash = event_set_hash(events)
    recorded_hash = event_payload.get("metadata", {}).get("event_hash")
    if recorded_hash is not None and recorded_hash != source_hash:
        raise SystemExit(f"event hash mismatch in {ev_path}: recorded={recorded_hash} actual={source_hash}")
    print(f"[pin] pinned events từ {ev_path}: {len(events)}", flush=True)
    cells = defaultdict(list)
    for e in events:
        cells[(e["true_task"], e["routed_task"])].append(e)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.model_max_length = int(1e9)
    # was <root>/t5_configs and <root>/CL_Benchmark; both were moved under data/
    cfg_dir = f"{args.root}/data/t5_configs/gen_script_long_{tag}_t5_configs/{last}"
    ex_all = load_cl_dataset(f"{args.root}/data/CL_Benchmark", cfg_dir, "test", max_num_instances=None)
    by_task = defaultdict(list)
    for ex in ex_all:
        by_task[ex["Dataset"]].append(ex)

    res = {}
    for br, rd in RUNS.items():
        for i, t in enumerate(TASKS):
            swd = f"{rd}/outputs/{i+1}-{t}/saved_weights"
            if not os.path.exists(f"{swd}/lora_weights_A.pt"):
                raise SystemExit(f"THIẾU expert {br}: {swd}/lora_weights_A.pt")
        model, _ = backbone.build_sepia_t5(args.model, lora_r=args.lora_r, lora_alpha=32,
                                           lora_dropout=0.0, cur_task_id=T - 1, attach_encoder=False)
        for i, t in enumerate(TASKS):
            swd = f"{rd}/outputs/{i+1}-{t}/saved_weights"
            a = torch.load(f"{swd}/lora_weights_A.pt", map_location="cpu", weights_only=True)
            b = torch.load(f"{swd}/lora_weights_B.pt", map_location="cpu", weights_only=True)
            expert_bank.load_previous_expert(model, a, b)
        model.to(args.device)
        coll = Seq2SeqCollator(tokenizer=tok, model=model, max_source_length=512, max_target_length=50)
        out = {}
        for (u, t), evs in sorted(cells.items(), key=lambda kv: -len(kv[1])):
            exs = [by_task[u][e["sample_idx"]] for e in evs]
            nt = nll_under_expert(model, coll, exs, idx_of[t], T, args.device, args.batch_size)
            nu = nll_under_expert(model, coll, exs, idx_of[u], T, args.device, args.batch_size)
            out[(u, t)] = {
                "nll_routed": nt,
                "nll_oracle": nu,
                "direction": evs[0]["direction"],
            }
        res[br] = out
        print(f"[pin] {br}: scored {len(out)} cells", flush=True)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    pair_rows = event_payload.get("pair_eligibility", [])
    eligible_pairs = {
        (str(row["u"]), str(row["t"]))
        for row in pair_rows if bool(row.get("eligible", False))
    }
    eligible_receivers = {
        str(row["t"]) for row in pair_rows if bool(row.get("eligible", False))
    }
    exact_pair_eligibility = bool(pair_rows)
    # Legacy event files did not contain the exact (u,t) table. Keep their old
    # receiver-level sanity check, but never label it pair-exact.
    G = eligible_receivers if exact_pair_eligibility else GATED[tag]
    print(f"\n{'cell':22}{'dir':>6}{'N':>5} {'Δrouted':>9} {'Δoracle':>9} {'ΔC':>8}", flush=True)
    sanity_bad = []
    pair_ineligible_spillover = []
    rows_out = []
    events_out = []
    for k in sorted(res["on"], key=lambda key: -len(cells[key])):
        on, off, evs = res["on"][k], res["off"][k], cells[k]
        rt_on, or_on = on["nll_routed"], on["nll_oracle"]
        rt_off, or_off = off["nll_routed"], off["nll_oracle"]
        N, d = len(evs), on["direction"]
        pair_eligible = (
            k in eligible_pairs if exact_pair_eligibility
            else evs[0].get("dr_pair_eligible")
        )
        cell_events = []
        for idx, event in enumerate(evs):
            row = {
                "event_id": event["event_id"],
                "u": k[0], "t": k[1], "sample_idx": event["sample_idx"],
                "direction": d,
                "dr_pair_eligible": (
                    pair_eligible if exact_pair_eligibility
                    else event.get("dr_pair_eligible")
                ),
                "nll_routed_on": float(rt_on[idx]),
                "nll_oracle_on": float(or_on[idx]),
                "nll_routed_off": float(rt_off[idx]),
                "nll_oracle_off": float(or_off[idx]),
            }
            row["C_on"] = row["nll_routed_on"] - row["nll_oracle_on"]
            row["C_off"] = row["nll_routed_off"] - row["nll_oracle_off"]
            row["delta_C_on_minus_off"] = row["C_on"] - row["C_off"]
            cell_events.append(row)
        events_out.extend(cell_events)
        d_routed = float(np.mean(rt_on - rt_off))
        d_oracle = float(np.mean(or_on - or_off))
        d_stats = mean_ci95([row["delta_C_on_minus_off"] for row in cell_events])
        rt_on_mean, rt_off_mean = float(rt_on.mean()), float(rt_off.mean())
        or_on_mean, or_off_mean = float(or_on.mean()), float(or_off.mean())
        rows_out.append({
            "u": k[0], "t": k[1], "dir": d, "N": N,
            "dr_pair_eligible": pair_eligible,
            "d_routed": d_routed, "d_oracle": d_oracle,
            "d_C": d_stats["mean"], "d_C_se": d_stats["se"],
            "d_C_ci95": d_stats["ci95"],
            "rt_on": rt_on_mean, "rt_off": rt_off_mean,
            "or_on": or_on_mean, "or_off": or_off_mean,
        })
        # Exact pair eligibility is reported separately. The strict equality
        # invariant is valid only when receiver t had no active pair at all;
        # training t on another pair can legitimately spill over to u->t.
        if k[1] not in G and abs(d_routed) > 1e-3:
            sanity_bad.append((f"{k[0]}->{k[1]}", d_routed))
        elif exact_pair_eligibility and not pair_eligible and abs(d_routed) > 1e-3:
            pair_ineligible_spillover.append((f"{k[0]}->{k[1]}", d_routed))
        if N >= 5:
            tagtxt = ""
            if k[1] not in G:
                tagtxt = "  [t UNGATED → PHẢI ~0]" if abs(d_routed) > 1e-3 else "  [sanity ✓]"
            print(f"{k[0]+'->'+k[1]:22}{d:>6}{N:>5} {d_routed:>+9.3f} "
                  f"{d_oracle:>+9.3f} {d_stats['mean']:>+8.3f}{tagtxt}", flush=True)

    lower_events = [row for row in events_out if row["direction"] == "lower"]
    eligible_events = [
        row for row in lower_events if row.get("dr_pair_eligible") is True
    ]

    def paired_summary(rows):
        c_on = mean_ci95([row["C_on"] for row in rows])
        c_off = mean_ci95([row["C_off"] for row in rows])
        delta = mean_ci95([row["delta_C_on_minus_off"] for row in rows])
        rho_local = (
            1.0 - c_on["mean"] / c_off["mean"]
            if c_off["mean"] not in (None, 0.0) else None
        )
        return {"C_on": c_on, "C_off": c_off, "paired_delta": delta, "rho": rho_local}

    lower_summary = paired_summary(lower_events)
    eligible_summary = paired_summary(eligible_events)
    clo, clf = lower_summary["C_on"]["mean"], lower_summary["C_off"]["mean"]
    rho = 1 - clo / clf if clo is not None and clf not in (None, 0.0) else None
    rho_text = f"{rho:+.3f}" if rho is not None else "n/a"
    clo_text = f"{clo:.3f}" if clo is not None else "n/a"
    clf_text = f"{clf:.3f}" if clf is not None else "n/a"
    print(f"\nC_lower(on)={clo_text}  C_lower(off)={clf_text}  ρ_pinned={rho_text}", flush=True)
    if sanity_bad:
        print(f"\n!!! SANITY FAIL — receiver ungated mà Δrouted≠0 (event vẫn chưa pin đúng hoặc off-expert lệch):", flush=True)
        for name, dv in sorted(sanity_bad, key=lambda x: -abs(x[1]))[:10]:
            print(f"    {name}: Δrouted={dv:+.4f}", flush=True)
    else:
        print("\nSANITY ✓ — mọi receiver ungated có Δrouted≈0 → event PIN đúng, số dùng được.", flush=True)

    result = {
        "order": tag, "n_events": len(events), "event_hash": source_hash,
        "exact_pair_eligibility": exact_pair_eligibility,
        "C_lower_on": clo, "C_lower_off": clf, "rho_pinned": rho,
        "lower_paired": lower_summary, "eligible_lower_paired": eligible_summary,
        "sanity_bad": sanity_bad,
        "pair_ineligible_spillover": pair_ineligible_spillover,
        "cells": rows_out, "events": events_out,
    }
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(f"[pin] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
