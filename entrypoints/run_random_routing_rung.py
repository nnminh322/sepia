#!/usr/bin/env python3
"""Score the "isolation + RANDOM routing" rung of the ablation ladder.

Ladder: SeqLoRA (shared path) -> isolation+random routing -> isolation+simple
router -> +geometry -> +DR -> +copula -> oracle.

This script quantifies the "isolation+random routing" rung purely from the
frozen ``outputs/pred_cache/<task>/expert_<idx>.jsonl`` generation cache — no
GPU, no router forward pass. For every held-out test example we draw a
uniformly random expert index in ``[0, len(tasks))`` (independent of the
example's true task) and look up that (task, expert) pair's cached
prediction, exactly the way ``predict_ablation_ap.predict_from_decisions``
already accounts for router-produced decisions. Reusing that function keeps
the uncovered-pair bookkeeping (GPU top-up list) and the AP floor / covered-
only convention IDENTICAL across every rung of the ladder.

NOTE: ``ROUTER_PRESETS['random_k5']`` in ``t5_ablation_config`` is a random
*partition* (k-means replaced by a random balanced cluster assignment at
build time) — a different expert bank, not random routing over the existing
bank. It cannot be reused here.

Because random routing scatters lookups uniformly over T experts per task
while the cache was typically populated by a much narrower set of routing
policies, MOST (task, expert) pairs it hits are usually never cached. This
script prints the uncovered-lookup totals loudly and refuses to imply the
covered-only AP is trustworthy when coverage is not high.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

from src.sigroute.ablation.predict_ap import (
    METRIC_FNS,
    PredCache,
    load_final_predictions,
    predict_from_decisions,
    em_percent,
)
from src.sigroute.ablation.config import ORDERS, normalize_order

# Coverage below this fraction of total lookups is flagged as untrustworthy
# for the covered-only AP figure (the floor figure remains well-defined
# regardless of coverage, since it counts every uncovered lookup as wrong).
COVERAGE_TRUST_THRESHOLD = 0.5


def _mean_std(values: List[float]) -> Dict[str, float | None]:
    clean = [v for v in values if v is not None]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(clean)), "std": float(np.std(clean)), "n": len(clean)}


def draw_random_decisions(
    tasks: List[str], expected_n: Dict[str, int], rng: np.random.Generator
) -> Dict[str, List[int]]:
    """Uniform random expert index in [0, len(tasks)) per example, per task."""
    n_experts = len(tasks)
    return {
        t: rng.integers(0, n_experts, size=expected_n[t]).tolist()
        for t in tasks
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run_dir", required=True, help="completed bank holding outputs/pred_cache")
    ap.add_argument("--order", required=True, help="long_order3 / long_order4 / superni_order1 / superni_order2")
    ap.add_argument("--seeds", default="0,1,2,3,4", help="comma-separated RNG seeds, one rung score each")
    ap.add_argument("--split", choices=("test",), default="test",
                     help="cache rows are test-indexed; only test is scoreable")
    ap.add_argument("--metric", choices=tuple(METRIC_FNS), default="em",
                    help="per-example scorer: 'em' (Long Sequence, default) or "
                         "'rougeL' (SuperNI stemmed ROUGE-L F1)")
    ap.add_argument("--out", required=True, help="path to write the JSON report")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--seeds resolved to an empty list")

    tasks = list(ORDERS[normalize_order(args.order)])
    grouped = load_final_predictions(args.run_dir, tasks)
    refs = {t: [row["label"] for row in grouped[t]] for t in tasks}
    expected_n = {t: len(refs[t]) for t in tasks}
    n_total = sum(expected_n.values())
    cache = PredCache(args.run_dir, expected_n)
    idx_of = {t: i for i, t in enumerate(tasks)}

    scorer = METRIC_FNS[args.metric]
    full_run_em = {t: em_percent([row["prediction"] for row in grouped[t]], refs[t], scorer) for t in tasks}
    full_run_ap = float(np.mean(list(full_run_em.values())))

    print(f"[random-rung] order={normalize_order(args.order)}  tasks={len(tasks)}  n_total={n_total}")
    print(f"[random-rung] full run reproduced AP = {full_run_ap:.2f} (context anchor, not this rung's score)")
    print(f"[random-rung] seeds = {seeds}")

    per_seed_reports = []
    agg_uncovered_pairs: Dict[tuple, int] = {}
    total_uncovered_lookups_all_seeds = 0

    for seed in seeds:
        rng = np.random.default_rng(seed)
        decisions = draw_random_decisions(tasks, expected_n, rng)
        predicted = predict_from_decisions(tasks, decisions, cache, refs, scorer)

        routing_acc = sum(
            sum(1 for e in decisions[t] if e == idx_of[t]) for t in tasks
        ) / n_total

        topup = predicted["gpu_topup_pairs"]
        n_uncovered = sum(p["n_examples"] for p in topup)
        total_uncovered_lookups_all_seeds += n_uncovered
        for p in topup:
            key = (p["task"], p["expert_idx"])
            agg_uncovered_pairs[key] = agg_uncovered_pairs.get(key, 0) + p["n_examples"]

        coverage = predicted["total_coverage"]
        seed_report = {
            "seed": seed,
            "ap_floor_uncovered_as_zero": predicted["ap_floor_uncovered_as_zero"],
            "ap_covered_only": predicted["ap_covered_only"],
            "total_coverage": coverage,
            "routing_acc": routing_acc,
            "n_uncovered_lookups": n_uncovered,
            "n_uncovered_pairs": len(topup),
            "top_uncovered_pairs": topup[:10],
            "per_task": predicted["per_task"],
            "coverage_trustworthy": coverage >= COVERAGE_TRUST_THRESHOLD,
        }
        per_seed_reports.append(seed_report)

        cov_str = f"{predicted['ap_covered_only']:.2f}" if predicted["ap_covered_only"] is not None else "n/a"
        trust_flag = "" if seed_report["coverage_trustworthy"] else "  [LOW COVERAGE -- UNTRUSTWORTHY]"
        print(
            f"[random-rung] seed={seed:<3d} "
            f"AP_floor={predicted['ap_floor_uncovered_as_zero']:6.2f}  "
            f"AP_covered_only={cov_str:>6s}  "
            f"coverage={coverage:6.1%}  "
            f"routing_acc={routing_acc:6.4f} (~1/{len(tasks)}={1.0/len(tasks):.4f} expected)  "
            f"uncovered={n_uncovered}/{n_total}{trust_flag}"
        )

    ap_floor_vals = [r["ap_floor_uncovered_as_zero"] for r in per_seed_reports]
    ap_covered_vals = [r["ap_covered_only"] for r in per_seed_reports]
    coverage_vals = [r["total_coverage"] for r in per_seed_reports]
    routing_acc_vals = [r["routing_acc"] for r in per_seed_reports]

    aggregate = {
        "ap_floor_uncovered_as_zero": _mean_std(ap_floor_vals),
        "ap_covered_only": _mean_std(ap_covered_vals),
        "total_coverage": _mean_std(coverage_vals),
        "routing_acc": _mean_std(routing_acc_vals),
    }

    mean_coverage = aggregate["total_coverage"]["mean"] or 0.0
    coverage_overall_trustworthy = mean_coverage >= COVERAGE_TRUST_THRESHOLD

    top_agg_uncovered = [
        {"task": t, "expert_idx": e, "n_examples": c}
        for (t, e), c in sorted(agg_uncovered_pairs.items(), key=lambda kv: -kv[1])
    ][:20]

    print("")
    print("=" * 78)
    print("[random-rung] HONESTY GUARD -- uncovered-lookup accounting (summed over all seeds)")
    print(
        f"[random-rung] total uncovered lookups across {len(seeds)} seeds: "
        f"{total_uncovered_lookups_all_seeds} / {n_total * len(seeds)} draws "
        f"({total_uncovered_lookups_all_seeds / (n_total * len(seeds)):.1%})"
    )
    print(f"[random-rung] mean coverage = {mean_coverage:.1%}  "
          f"(trust threshold = {COVERAGE_TRUST_THRESHOLD:.0%})")
    if not coverage_overall_trustworthy:
        print(
            "[random-rung] *** COVERAGE IS LOW: AP-covered-only is NOT a reliable estimate of "
            "random-routing quality. Most random (task, expert) draws were never generated and "
            "are excluded from AP-covered-only, biasing it toward whatever narrow slice of pairs "
            "happens to be cached. Treat AP-floor (uncovered->0) as the only defensible number, "
            "or GPU-top-up the missing pairs before trusting AP-covered-only. ***"
        )
    else:
        print("[random-rung] coverage is high enough that AP-covered-only is plausibly informative.")
    print("[random-rung] top uncovered (task, expert) pairs, aggregated over all seeds:")
    for pair in top_agg_uncovered[:10]:
        print(f"      {pair['task']:12s} -> expert_{pair['expert_idx']:<2d} ({pair['n_examples']} draws, summed)")
    print("=" * 78)

    print("")
    print("[random-rung] SUMMARY (mean +/- std across seeds):")
    for key in ("ap_floor_uncovered_as_zero", "ap_covered_only", "total_coverage", "routing_acc"):
        m = aggregate[key]
        if m["mean"] is None:
            print(f"    {key:28s} = n/a (no seed produced a value)")
        elif key == "total_coverage":
            print(f"    {key:28s} = {m['mean']:.1%} +/- {m['std']:.1%}  (n={m['n']})")
        elif key == "routing_acc":
            print(f"    {key:28s} = {m['mean']:.4f} +/- {m['std']:.4f}  (n={m['n']})")
        else:
            print(f"    {key:28s} = {m['mean']:.2f} +/- {m['std']:.2f}  (n={m['n']})")

    honesty_note = (
        "Random routing draws a uniform expert index per example irrespective of the "
        "true task, so most (task, expert) lookups fall outside whatever pairs the "
        "cache happens to hold and are reported as GPU top-up misses. "
        "ap_floor_uncovered_as_zero (uncovered scored as wrong) is well-defined at any "
        "coverage level and is the honest headline number for this rung. "
        "ap_covered_only is meaningful ONLY when total_coverage is high "
        f"(>= {COVERAGE_TRUST_THRESHOLD:.0%} used here as the trust threshold); at low "
        "coverage it is computed over a small, non-random subset of cached pairs and "
        "must not be quoted as the rung's score."
    )

    report = {
        "run_dir": os.path.abspath(args.run_dir),
        "order": normalize_order(args.order),
        "tasks": tasks,
        "n_total": n_total,
        "seeds": seeds,
        "full_run": {"per_task_em": full_run_em, "ap": full_run_ap},
        "per_seed": per_seed_reports,
        "aggregate": aggregate,
        "coverage_trust_threshold": COVERAGE_TRUST_THRESHOLD,
        "coverage_overall_trustworthy": coverage_overall_trustworthy,
        "total_uncovered_lookups_all_seeds": total_uncovered_lookups_all_seeds,
        "total_draws_all_seeds": n_total * len(seeds),
        "top_uncovered_pairs_aggregate": top_agg_uncovered,
        "honesty_note": honesty_note,
    }

    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(f"\n[random-rung] wrote {args.out}")


if __name__ == "__main__":
    main()
