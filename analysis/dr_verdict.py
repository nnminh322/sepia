#!/usr/bin/env python3
"""DR verdict: does DR-v2 revive the receiver's answer ranking on misroutes?

Controlled forced-choice comparison across the branches that share ONE router
(original / _droff / _drv2). The router is identical across splice branches, so
routing the test set once yields the SAME misroute event list for all of them —
the comparison is clean without any per-branch re-routing.

For each misroute event (true task u -> receiving expert t), we score every
answer in u's schema V_u under the receiving expert f_t and check whether the
argmax equals the gold answer (token-mean sequence log-prob, matching the probe
that produced the 42.1% baseline). DR-v2 only retrains the GATED experts, so:

  * cells with receiver t in GATED  -> f_t differs across branches (treated);
  * cells with receiver t not gated -> f_t identical (structural placebo).

Usage:
  python dr_verdict.py --root <container> --order order3 \
      --model /kaggle/input/.../t5-large --out /kaggle/working/dr_verdict_o3.json
"""
from __future__ import annotations
import argparse, copy, json, os, sys
from collections import defaultdict
import numpy as np, torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

ORD = {
    "order3": ("yelp,amazon,mnli,cb,copa,qqp,rte,imdb,sst2,dbpedia,agnews,yahoo,multirc,boolq,wic", "wic"),
    "order4": ("mnli,cb,wic,copa,qqp,boolq,rte,imdb,yelp,amazon,sst2,dbpedia,agnews,multirc,yahoo", "yahoo"),
}
GATED = {
    "order3": {"amazon", "cb", "qqp", "rte", "imdb", "dbpedia", "agnews", "yahoo", "multirc", "boolq"},
    "order4": {"cb", "qqp", "boolq", "rte", "yelp", "amazon", "dbpedia", "agnews", "multirc", "yahoo"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--order", required=True, choices=["order3", "order4"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=48)
    # Refactor leftover: these three were derived from --root with the
    # PRE-refactor names (<root>/logs_and_outputs, <root>/embeddings_t5,
    # <root>/CL_Benchmark, <root>/t5_configs), none of which resolve any more.
    # Defaults follow the current layout; each one is overridable for a
    # container (GPU-machine artifact dump) laid out differently.
    ap.add_argument("--run_root", default=None,
                    help="dir holding the sigroute_t5l_long_<order>_s42[_suffix] runs; "
                         "default <root>/outputs/logs_and_outputs")
    ap.add_argument("--emb_dir", default=None,
                    help="benchmark-level embedding dir holding <task>/test.npz; "
                         "default <root>/data/embeddings_t5/t5-large/Long_Sequence")
    ap.add_argument("--data_dir", default=None,
                    help="CL_Benchmark root; default <root>/data/CL_Benchmark")
    ap.add_argument("--t5_configs", default=None,
                    help="t5_configs root; default <root>/data/t5_configs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.root); os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import src.sigroute.backbone.t5 as backbone
    import src.sigroute.expert.bank as expert_bank
    from src.sigroute.router.router import TBDPENRouter
    from src.sigroute.data.cl_datasets import Seq2SeqCollator, load_cl_dataset
    from transformers import AutoTokenizer

    tag = a.order
    tasks_csv, last = ORD[tag]; TASKS = tasks_csv.split(","); T = len(TASKS)
    idx_of = {t: i for i, t in enumerate(TASKS)}; G = GATED[tag]
    # was <root>/embeddings_t5/... — the refactor moved it under data/.
    EMB = a.emb_dir or f"{a.root}/data/embeddings_t5/t5-large/Long_Sequence"
    norm = lambda s: " ".join(str(s).strip().lower().split())

    # branches present (short name -> run suffix)
    # was <root>/logs_and_outputs/<run> — runs now live under outputs/.
    run_root = a.run_root or f"{a.root}/outputs/logs_and_outputs"
    cand = {"off": "_droff", "v1(orig)": "", "v2": "_drv2"}
    runs = {}
    for name, suf in cand.items():
        rd = f"{run_root}/sigroute_t5l_long_{tag}_s42{suf}"
        if os.path.exists(f"{rd}/outputs/{T}-{last}/saved_weights/lora_weights_A.pt"):
            runs[name] = rd
    print(f"[verdict] nhánh có mặt: {list(runs)}")
    if not runs:
        raise SystemExit("Không thấy nhánh nào — kiểm tra --root / --order.")
    # REF = hệ "không-DR-đặc-biệt" để làm baseline free-decode + restricted-no-DR
    REF = "off" if "off" in runs else ("v1(orig)" if "v1(orig)" in runs else next(iter(runs)))

    # ── examples + schema V_u (từ gold observed = target train của u) ──
    # was <root>/CL_Benchmark and <root>/t5_configs — both moved under data/.
    data_dir = a.data_dir or f"{a.root}/data/CL_Benchmark"
    t5_configs = a.t5_configs or f"{a.root}/data/t5_configs"
    ex_all = load_cl_dataset(data_dir,
                             f"{t5_configs}/gen_script_long_{tag}_t5_configs/{last}",
                             "test", max_num_instances=None)
    by_task = defaultdict(list)
    for ex in ex_all:
        by_task[ex["Dataset"]].append(ex)
    schema = {t: sorted({norm(e["Instance"]["label"]) for e in by_task[t]}) for t in TASKS}

    # ── route ONCE with the shared router → pin misroute events ──
    d = int(np.load(f"{EMB}/{TASKS[0]}/test.npz", allow_pickle=True)["embeddings"].shape[1])
    any_run = next(iter(runs.values()))
    r = TBDPENRouter(d=d); r.load(f"{any_run}/outputs/{T}-{last}/saved_weights")
    eid = [str(x) for x in r._expert_ids]
    events = []
    for t in TASKS:
        H = np.load(f"{EMB}/{t}/test.npz", allow_pickle=True)["embeddings"].astype(np.float32)
        for s0 in range(0, len(H), 2048):
            L = np.asarray(r.route_debug(H[s0:s0 + 2048])["final_logits"])
            for i in range(len(L)):
                t1 = eid[int(np.argmax(L[i]))]
                if t1 != t:
                    events.append({"u": t, "t": t1, "idx": s0 + i})
    cells = defaultdict(list)
    for e in events:
        cells[(e["u"], e["t"])].append(e)
    print(f"[verdict] misroute events (pinned): {len(events)} | cells: {len(cells)}")

    tok = AutoTokenizer.from_pretrained(a.model); tok.model_max_length = int(1e9)

    def restricted_acc(run_dir):
        """restricted(receiver) per cell dưới f_t của nhánh này; oracle dưới f_u của nhánh này."""
        model, _ = backbone.build_sepia_t5(a.model, lora_r=8, lora_alpha=32, lora_dropout=0.0,
                                           cur_task_id=T - 1, attach_encoder=False)
        for i, t in enumerate(TASKS):
            swd = f"{run_dir}/outputs/{i+1}-{t}/saved_weights"
            A = torch.load(f"{swd}/lora_weights_A.pt", map_location="cpu", weights_only=True)
            B = torch.load(f"{swd}/lora_weights_B.pt", map_location="cpu", weights_only=True)
            expert_bank.load_previous_expert(model, A, B)
        model.to(a.device).eval()
        coll = Seq2SeqCollator(tokenizer=tok, model=model, max_source_length=512, max_target_length=50)

        @torch.no_grad()
        def pick(exs, opts, e):
            flat = []
            for ex in exs:
                for o in opts:
                    q = copy.deepcopy(ex); q["Instance"]["label"] = o; flat.append(q)
            sc = []
            for s0 in range(0, len(flat), a.batch):
                b = coll(flat[s0:s0 + a.batch]); n = b["input_ids"].shape[0]
                expert_bank.set_routing_weights(model, expert_bank.one_hot_routing([e] * n, T, a.device))
                lab = b["labels"].to(a.device)
                lg = model(input_ids=b["input_ids"].to(a.device),
                           attention_mask=b["attention_mask"].to(a.device), labels=lab).logits
                ls = torch.log_softmax(lg.float(), -1); safe = lab.clone(); safe[safe == -100] = 0
                tl = ls.gather(-1, safe.unsqueeze(-1)).squeeze(-1); m = (lab != -100).float()
                sc.append(((tl * m).sum(-1) / m.sum(-1).clamp(min=1)).cpu().numpy())
            sc = np.concatenate(sc).reshape(len(exs), len(opts))
            expert_bank.set_routing_weights(model, None)
            return [opts[j] for j in sc.argmax(1)]

        @torch.no_grad()
        def gen(exs, e):  # free-decode (không rescue): sinh tự do dưới expert e
            outs = []
            for s0 in range(0, len(exs), a.batch):
                b = coll(exs[s0:s0 + a.batch]); n = b["input_ids"].shape[0]
                expert_bank.set_routing_weights(model, expert_bank.one_hot_routing([e] * n, T, a.device))
                y = model.generate(input_ids=b["input_ids"].to(a.device),
                                   attention_mask=b["attention_mask"].to(a.device),
                                   max_length=50, num_beams=1)
                outs += tok.batch_decode(y, skip_special_tokens=True)
            expert_bank.set_routing_weights(model, None)
            return outs

        rec, ora, fd = {}, {}, {}
        for (u, t), evs in cells.items():
            exs = [by_task[u][e["idx"]] for e in evs]; gold = [norm(x["Instance"]["label"]) for x in exs]
            opts = schema[u]
            aw = pick(exs, opts, idx_of[t]); ao = pick(exs, opts, idx_of[u])
            yfree = gen(exs, idx_of[t])                       # sinh tự do dưới expert nhầm
            rec[(u, t)] = float(np.mean([x == g for x, g in zip(aw, gold)]))
            ora[(u, t)] = float(np.mean([x == g for x, g in zip(ao, gold)]))
            fd[(u, t)] = float(np.mean([norm(y) == g for y, g in zip(yfree, gold)]))
        del model
        if a.device == "cuda":
            torch.cuda.empty_cache()
        return rec, ora, fd

    REC, ORA, FD = {}, {}, {}
    for name, rd in runs.items():
        REC[name], ORA[name], FD[name] = restricted_acc(rd)
        print(f"[verdict] đo xong nhánh {name}")

    order_names = [n for n in ["off", "v1(orig)", "v2"] if n in runs]
    ceil = ORA.get("v1(orig)", ORA.get("off", ORA[order_names[0]]))  # oracle dưới f_u
    fd_ref = FD[REF]  # free-decode dưới expert nhầm của hệ không-DR (baseline "không vớt")

    def wmean(dct, cellset):
        num = sum(dct[k] * len(cells[k]) for k in cellset)
        den = sum(len(cells[k]) for k in cellset)
        return num / den if den else None

    def rescue_rate(q_method, q_base, q_oracle):
        return (q_method - q_base) / (q_oracle - q_base) if (q_oracle - q_base) > 1e-9 else None

    all_mis = list(cells.keys())
    treated = [k for k in cells if k[1] in G and idx_of[k[0]] < idx_of[k[1]]]  # receiver gated & lower
    placebo = [k for k in cells if k[1] not in G]                              # receiver ungated

    def rescue_table(cellset, title):
        N = sum(len(cells[k]) for k in cellset)
        q_fd = wmean(fd_ref, cellset)
        q_or = wmean(ceil, cellset)
        print(f"\n== RESCUE RATE — {title} (N={N}) ==")
        print(f"   {'level':30}{'EM misroute':>13}{'RR':>8}")
        print(f"   {'free-decode (không vớt) [%s]' % REF:30}{q_fd*100:>12.1f}%{0.0:>7.0f}%")
        q_nodr = wmean(REC[REF], cellset)  # restricted scoring, hệ không-DR
        rr = rescue_rate(q_nodr, q_fd, q_or)
        print(f"   {'+ restricted scoring':30}{q_nodr*100:>12.1f}%{(rr*100 if rr else 0):>7.1f}%")
        if "v2" in runs:
            q_dr = wmean(REC["v2"], cellset)
            rr2 = rescue_rate(q_dr, q_fd, q_or)
            print(f"   {'+ restricted + DR (v2)':30}{q_dr*100:>12.1f}%{(rr2*100 if rr2 else 0):>7.1f}%")
        print(f"   {'oracle (trần)':30}{q_or*100:>12.1f}%{100.0:>7.0f}%")

    rescue_table(all_mis, "TẤT CẢ misroute")            # headline: rescue toàn bộ lỗi định tuyến
    if treated:
        rescue_table(treated, "TREATED = phạm vi DR (receiver gated & lower)")

    # per-cell restricted-acc (chỉ hữu ích khi có >1 nhánh để so)
    if len(order_names) >= 2 and treated:
        print(f"\n{'cell':22}{'N':>4} " + " ".join(f"{n:>9}" for n in order_names) + f"{'oracle':>9}")
        for k in sorted(treated, key=lambda k: -len(cells[k])):
            if len(cells[k]) < 5:
                continue
            row = " ".join(f"{REC[n][k]*100:>8.1f}%" for n in order_names)
            print(f"{k[0]+'->'+k[1]:22}{len(cells[k]):>4} {row} {ceil[k]*100:>8.1f}%")

    plac_ok = True
    if len(order_names) >= 2:
        print("\n== PLACEBO (receiver KHÔNG gated → phải KHỚP across nhánh) ==")
        for k in sorted(placebo, key=lambda k: -len(cells[k]))[:6]:
            if len(cells[k]) < 5:
                continue
            vals = {n: REC[n][k] for n in order_names}
            span = max(vals.values()) - min(vals.values())
            ok = span < 1e-6
            plac_ok &= ok
            print(f"  {k[0]+'->'+k[1]:20} " + " ".join(f"{n}={vals[n]*100:.1f}%" for n in order_names) +
                  f"  [{'✓ khớp' if ok else '✗ LỆCH %.3f' % span}]")

    # ── VERDICT ──
    A = {n: wmean(REC[n], treated) for n in order_names} if treated else {}
    print("\n" + "=" * 60)
    if not plac_ok:
        print("⚠ PLACEBO LỆCH — receiver ungated đáng lẽ y hệt. Nghi test.npz/experts sai; số treated CHƯA tin được.")
    if treated and "off" in order_names and "v2" in order_names:
        d_alive = (A["v2"] - A["off"]) * 100
        print(f"DR-v2 vs KHÔNG-DR (off): Δ = {d_alive:+.1f}đ  →  {'SỐNG' if d_alive > 5 else ('mờ nhạt' if d_alive > 1 else 'CHẾT')}")
    elif "v2" not in runs:
        print("(chỉ có nhánh gốc → đo được RESCUE RATE của restricted-scoring; DR on/off cần splice+retrain _droff/_drv2)")
    if treated and "v1(orig)" in order_names and "v2" in order_names:
        d_fix = (A["v2"] - A["v1(orig)"]) * 100
        print(f"DR-v2 vs DR-v1 (full-vocab): Δ = {d_fix:+.1f}đ  →  {'redesign THẮNG' if d_fix > 3 else 'ngang/ thua'}")
    print("=" * 60)

    def rr_rows(cellset):
        q_fd = wmean(fd_ref, cellset); q_or = wmean(ceil, cellset)
        out = {"N": sum(len(cells[k]) for k in cellset), "free_decode": q_fd, "oracle": q_or,
               "restricted_noDR": wmean(REC[REF], cellset),
               "RR_restricted": rescue_rate(wmean(REC[REF], cellset), q_fd, q_or)}
        if "v2" in runs:
            out["restricted_DR"] = wmean(REC["v2"], cellset)
            out["RR_DR"] = rescue_rate(wmean(REC["v2"], cellset), q_fd, q_or)
        return out

    json.dump({"order": tag, "branches": list(runs), "ref": REF, "n_events": len(events),
               "rescue_all": rr_rows(all_mis),
               "rescue_treated": rr_rows(treated) if treated else None,
               "agg_treated_restricted": A,
               "cells": [{"u": k[0], "t": k[1], "N": len(cells[k]),
                          "free_decode_ref": fd_ref[k],
                          **{f"rec_{n}": REC[n][k] for n in order_names},
                          "oracle": ceil[k],
                          "treated": k in treated, "placebo": k[1] not in G} for k in cells]},
              open(a.out, "w"), indent=1)
    print(f"[verdict] wrote {a.out}")


if __name__ == "__main__":
    main()
