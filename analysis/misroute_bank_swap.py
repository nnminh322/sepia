#!/usr/bin/env python3
"""Bank-swap counterfactual for misrouted examples.

For a given routing-score cache (baseline rank-0 or a copula-rank sweep
entry), find the examples that the router misroutes in a given direction
(``old_to_new``: routed to an expert trained on a LATER task than the
example's own task; ``new_to_old``: the reverse; ``all``: every test
example for the task, regardless of routing correctness). For each
selected example, look up what the routed expert actually generated in TWO
frozen prediction caches -- a "full" (composition-aware) bank and a "base"
(CE-only) bank -- and compare exact-match accuracy on exactly the same
selected, commonly-covered examples in both banks.

This isolates whether the router's routing decision is more or less costly
depending on which expert bank absorbs it, without re-running any model:
everything is a lookup against ``outputs/pred_cache/<task>/expert_<idx>.jsonl``
via ``PredCache`` (see ``src.sigroute.ablation.predict_ap``).

Examples routed to a (task, expert) pair not present in a bank's pred_cache
are reported as an explicit GPU top-up list for that bank instead of being
silently dropped from its side while kept on the other.

A paired McNemar exact test (``scipy.stats.binomtest`` on the discordant
per-example EM outcomes) is reported for every ``--direction`` value, to
assess whether the base-vs-full EM delta on the commonly-covered selected
examples is statistically significant.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from copula_select_rank import _load_scores
from src.sigroute.evaluation.metrics_text import exact_match_score
from src.sigroute.ablation.predict_ap import PredCache, load_final_predictions
from src.sigroute.ablation.config import ORDERS, normalize_order


def _accumulate_topup(topup: Dict[Tuple[str, int], int], task: str, expert_idx: int) -> None:
    key = (task, expert_idx)
    topup[key] = topup.get(key, 0) + 1


def _topup_list(topup: Dict[Tuple[str, int], int]) -> List[dict]:
    return [
        {"task": t, "expert_idx": e, "n_examples": c}
        for (t, e), c in sorted(topup.items(), key=lambda kv: -kv[1])
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", required=True, help="long_order3 / long_order4 / superni_order1 / superni_order2")
    ap.add_argument("--rank", type=int, default=0, help="copula rank; 0 = baseline (Statistical-K5) score cache")
    ap.add_argument(
        "--direction",
        choices=("old_to_new", "new_to_old", "all"),
        default="old_to_new",
        help=(
            "old_to_new: routed expert index > owner task index; "
            "new_to_old: routed < owner; "
            "all: every test example for the task (no routing filter)"
        ),
    )
    ap.add_argument("--split", default="test")
    ap.add_argument("--baseline-score-cache", default=None, help="required when --rank=0")
    ap.add_argument("--rank-score-cache", default=None, help="required when --rank>0 (copula rank sweep npz)")
    ap.add_argument("--full-bank-run-dir", default=None, help="completed run holding the full (comp-aware) pred_cache")
    ap.add_argument("--base-bank-run-dir", default=None, help="completed run holding the base (ce_only) pred_cache")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    order = normalize_order(args.order)
    tasks = list(ORDERS[order])

    if args.rank == 0:
        if not args.baseline_score_cache:
            raise SystemExit("--baseline-score-cache is required when --rank=0")
        score_path = Path(args.baseline_score_cache)
    else:
        if not args.rank_score_cache:
            raise SystemExit("--rank-score-cache is required when --rank>0")
        score_path = Path(args.rank_score_cache)
    scores = _load_scores(score_path, tasks, args.split, args.rank)

    if not args.full_bank_run_dir:
        raise SystemExit("--full-bank-run-dir is required")
    if not args.base_bank_run_dir:
        raise SystemExit("--base-bank-run-dir is required")

    # Refs and expected example counts come from the full bank's own final
    # predictions (same protocol as predict_ablation_ap.py); both PredCache
    # instances are validated against these same counts so misroute indices
    # join cleanly into either bank.
    grouped_full = load_final_predictions(args.full_bank_run_dir, tasks)
    refs = {t: [row["label"] for row in grouped_full[t]] for t in tasks}
    expected_n = {t: len(refs[t]) for t in tasks}

    full_cache = PredCache(args.full_bank_run_dir, expected_n)
    base_cache = PredCache(args.base_bank_run_dir, expected_n)

    base_hits = 0
    full_hits = 0
    common_covered = 0
    n_misroute_total = 0
    n_full_better = 0
    n_base_better = 0
    per_task: Dict[str, dict] = {}
    base_topup: Dict[Tuple[str, int], int] = {}
    full_topup: Dict[Tuple[str, int], int] = {}

    for owner, task in enumerate(tasks):
        decisions = np.argmax(scores[task], axis=1)
        if args.direction == "old_to_new":
            misroute_idx = np.flatnonzero(decisions > owner)
        elif args.direction == "new_to_old":
            misroute_idx = np.flatnonzero(decisions < owner)
        else:  # "all": every test example, no routing-correctness filter
            misroute_idx = np.arange(decisions.size)
        n_misroute = int(misroute_idx.size)
        n_misroute_total += n_misroute

        task_base_hits = 0
        task_full_hits = 0
        task_covered = 0
        for i in misroute_idx.tolist():
            expert_idx = int(decisions[i])
            base_preds = base_cache.get(task, expert_idx)
            full_preds = full_cache.get(task, expert_idx)
            base_ok = base_preds is not None
            full_ok = full_preds is not None
            if not base_ok:
                _accumulate_topup(base_topup, task, expert_idx)
            if not full_ok:
                _accumulate_topup(full_topup, task, expert_idx)
            if not (base_ok and full_ok):
                # not commonly covered: skip from the paired aggregate so
                # base_bank/full_bank stay comparable on the same example set
                continue
            ref = refs[task][i]
            b_hit = bool(exact_match_score(base_preds[i], ref))
            f_hit = bool(exact_match_score(full_preds[i], ref))
            base_hits += int(b_hit)
            full_hits += int(f_hit)
            common_covered += 1
            task_base_hits += int(b_hit)
            task_full_hits += int(f_hit)
            task_covered += 1
            if f_hit and not b_hit:
                n_full_better += 1
            elif b_hit and not f_hit:
                n_base_better += 1

        task_base_em = 100.0 * task_base_hits / task_covered if task_covered else None
        task_full_em = 100.0 * task_full_hits / task_covered if task_covered else None
        per_task[task] = {
            "owner_idx": owner,
            "n_misroute": n_misroute,
            "covered": task_covered,
            "base_em": task_base_em,
            "full_em": task_full_em,
            "delta_em": (task_full_em - task_base_em) if task_covered else None,
        }

    base_em = 100.0 * base_hits / common_covered if common_covered else None
    full_em = 100.0 * full_hits / common_covered if common_covered else None

    n_discordant = n_full_better + n_base_better
    if n_discordant == 0:
        mcnemar_p = 1.0
    else:
        mcnemar_p = float(
            binomtest(min(n_full_better, n_base_better), n_discordant, 0.5).pvalue
        )

    report = {
        "order": order,
        "rank": args.rank,
        "direction": args.direction,
        "split": args.split,
        "n_misroute": n_misroute_total,
        "base_bank": {
            "run_dir": os.path.abspath(args.base_bank_run_dir),
            "em": base_em,
            "decoded_loss": (1.0 - base_em / 100.0) if base_em is not None else None,
            "covered": common_covered,
        },
        "full_bank": {
            "run_dir": os.path.abspath(args.full_bank_run_dir),
            "em": full_em,
            "decoded_loss": (1.0 - full_em / 100.0) if full_em is not None else None,
            "covered": common_covered,
        },
        "delta_em": (full_em - base_em) if (base_em is not None and full_em is not None) else None,
        "per_task": per_task,
        "topup_pairs": {
            "base_bank": _topup_list(base_topup),
            "full_bank": _topup_list(full_topup),
        },
        "mcnemar": {
            "n_discordant": n_discordant,
            "n_full_better": n_full_better,
            "n_base_better": n_base_better,
            "p_value": mcnemar_p,
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[misroute-bankswap] order={order} rank={args.rank} direction={args.direction} "
        f"n_misroute={n_misroute_total} common_covered={common_covered}"
    )
    if base_em is not None:
        print(
            f"[misroute-bankswap] base_bank EM={base_em:.2f} full_bank EM={full_em:.2f} "
            f"delta_em={report['delta_em']:.2f}"
        )
    else:
        print("[misroute-bankswap] no commonly-covered misroute examples")
    print(
        f"[misroute-bankswap] McNemar: n_discordant={n_discordant} "
        f"full_better={n_full_better} base_better={n_base_better} p_value={mcnemar_p:.4g}"
    )
    n_base_topup = sum(p["n_examples"] for p in report["topup_pairs"]["base_bank"])
    n_full_topup = sum(p["n_examples"] for p in report["topup_pairs"]["full_bank"])
    print(
        f"[misroute-bankswap] GPU top-up needed: base_bank {len(report['topup_pairs']['base_bank'])} pairs "
        f"({n_base_topup} ex), full_bank {len(report['topup_pairs']['full_bank'])} pairs ({n_full_topup} ex)"
    )
    print(f"[misroute-bankswap] wrote {output_path}")


if __name__ == "__main__":
    main()
