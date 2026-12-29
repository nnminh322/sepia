#!/usr/bin/env python3
"""CPU-only diagnostics for a finished SigRoute-T5 run (0 GPU, no embeddings needed).

Reads only the run's own logs + saved router, so it works from a Kaggle snapshot:
  1. Continual matrix a[j,i] from outputs/<n>-<task>/all_results.json  ->
     AP, forgetting FT, right-after-train Fwt, and the routing ORACLE-GAP
     (Fwt - AP = degradation attributable to routing under frozen experts). [Table 2]
  2. Signature diagnostics from the final tbdpen_stats.npz: K_t per task,
     cluster-size and mixture-weight distribution.                        [appendix]
  3. Overlap-graph diagnostics from the loaded router (_graph / _topology_summary):
     edge counts, cross-task edges, degree, w_ab distribution, and the fraction of
     regions where >=3 tasks compete (the >=3-way overlap the paper flags).[appendix]

Usage:
  python analysis/cpu_now.py \
      --run_dir outputs/logs_and_outputs/sigroute_t5l_long_order3_s42 \
      --task_order yelp,amazon,mnli,cb,copa,qqp,rte,imdb,sst2,dbpedia,agnews,yahoo,multirc,boolq,wic \
      --metric exact_match            # Long_Sequence=exact_match, SuperNI=eval_rougeL
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict
import numpy as np

_TIL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TIL not in sys.path:
    sys.path.insert(0, _TIL)


def continual_matrix(run_dir, order, metric):
    T = len(order)
    A = np.full((T, T), np.nan)
    for n, t in enumerate(order, 1):
        fp = os.path.join(run_dir, "outputs", f"{n}-{t}", "all_results.json")
        if not os.path.exists(fp):
            continue
        d = json.load(open(fp))
        for j, tj in enumerate(order[:n]):
            A[n - 1][j] = d.get(f"predict_{metric}_for_{tj}", np.nan)
    return A


def matrix_stats(A, order):
    T = len(order)
    ap = float(np.nanmean(A[T - 1]))
    fwt = float(np.mean([A[j][j] for j in range(T)]))
    per_fgt = {}
    fgts = []
    for j in range(T - 1):
        col = [A[n][j] for n in range(j, T - 1) if not np.isnan(A[n][j])]
        peak = max(col) if col else A[T - 1][j]
        f = peak - A[T - 1][j]
        per_fgt[order[j]] = round(float(f), 3)
        fgts.append(f)
    return {
        "AP": round(ap, 3),
        "Fwt_right_after_train": round(fwt, 3),
        "FT_forgetting": round(float(np.mean(fgts)), 3),
        "oracle_gap_routing": round(fwt - ap, 3),
        "per_task_forgetting": per_fgt,
    }


def signature_stats(stats_npz):
    z = np.load(stats_npz, allow_pickle=True)
    sd = z["stats_data"].item()
    Kmax = int(z["K"])
    per = {}
    all_sizes = []
    for t, v in sd.items():
        comps = v["components"]
        ns = [int(c["n"]) for c in comps]
        pis = [float(c["pi"]) for c in comps]
        per[t] = {"K_t": len(comps), "cluster_sizes": ns, "pi": [round(p, 3) for p in pis]}
        all_sizes += ns
    return {
        "K_max": Kmax,
        "K_t_values": sorted({p["K_t"] for p in per.values()}),
        "cluster_size_min": int(min(all_sizes)),
        "cluster_size_median": int(np.median(all_sizes)),
        "cluster_size_max": int(max(all_sizes)),
        "per_task": per,
    }


def graph_stats(router):
    g = router._graph
    ts = router._topology_summary
    n_nodes = len(g)
    directed_edges = sum(len(v) for v in g.values())
    weights, cross_w = [], []
    cross_nodes = 0
    competitors = defaultdict(set)  # node -> set of distinct OTHER tasks it touches
    degrees = []
    for key, neighs in g.items():
        degrees.append(len(neighs))
        has_cross = False
        for nk, w in neighs:
            weights.append(w)
            if nk[0] != key[0]:
                cross_w.append(w)
                competitors[key].add(nk[0])
                has_cross = True
        cross_nodes += int(has_cross)
    three_way = sum(1 for k, s in competitors.items() if len(s) >= 2)  # node's own + >=2 others => >=3 tasks
    def _q(a):
        a = np.asarray(a) if a else np.zeros(1)
        return {"min": round(float(a.min()), 4), "median": round(float(np.median(a)), 4),
                "max": round(float(a.max()), 4), "mean": round(float(a.mean()), 4)}
    return {
        "n_component_nodes": n_nodes,
        "directed_edges": directed_edges,
        "avg_degree": round(directed_edges / max(n_nodes, 1), 2),
        "degree_max": int(max(degrees) if degrees else 0),
        "nodes_with_cross_task_edge": cross_nodes,
        "cross_task_edge_fraction": round(len(cross_w) / max(len(weights), 1), 3),
        "regions_ge3_task_competition": three_way,
        "regions_ge3_fraction": round(three_way / max(n_nodes, 1), 3),
        "w_ab_all": _q(weights),
        "w_ab_cross_task": _q(cross_w),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--task_order", required=True)
    ap.add_argument("--metric", default="exact_match", help="exact_match (Long) | eval_rougeL (SuperNI)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    order = [t.strip() for t in args.task_order.split(",") if t.strip()]
    last = os.path.join(args.run_dir, "outputs", f"{len(order)}-{order[-1]}", "saved_weights")

    report = {"run_dir": args.run_dir, "metric": args.metric}
    A = continual_matrix(args.run_dir, order, args.metric)
    report["table2_continual"] = matrix_stats(A, order)

    stats_npz = os.path.join(last, "tbdpen_stats.npz")
    if os.path.exists(stats_npz):
        report["signature"] = signature_stats(stats_npz)
        d = report["signature"]["per_task"][order[0]]  # infer d not needed; router builds it
        from src.sigroute.router.router import TBDPENRouter
        dim = int(np.load(stats_npz, allow_pickle=True)["stats_data"].item()[order[0]]["components"][0]["mu"].shape[0])
        r = TBDPENRouter(d=dim)
        r.load(last)
        if r._graph:
            report["overlap_graph"] = graph_stats(r)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        json.dump(report, open(args.out, "w"), indent=2, ensure_ascii=False)
        print(f"\n[analyze_cpu_now] wrote {args.out}")


if __name__ == "__main__":
    main()
