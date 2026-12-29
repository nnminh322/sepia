#!/usr/bin/env python3
"""Falsification-first gate for a learned T5 continual router.

This script does not fit a router and never uses test labels for training.  It
audits a causal statistical-K5 router against the frozen expert bank already
stored by a completed run.  The report contains the measurements needed before
adding a regret-aware tilt head:

* causal task-ID retention and new-node capture events;
* final new-query->older-expert versus old-query->newer-expert errors;
* decoded routed regret (harmful / neutral / beneficial errors);
* continual AP/FT bounds from the prediction cache;
* task-ID, arrival-prefix, and full per-example decoded oracle bounds.

Missing prediction-cache pairs never become zero scores silently.  They widen
explicit lower/upper bounds and are printed as a generation top-up list.  Even
without a usable expert run, routing-only diagnostics are still emitted.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable, List, Mapping, Sequence

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.sigroute.embeddings.loader import _load_embeddings
from src.sigroute.evaluation.metrics_text import exact_match_score, rougeL_score
from src.sigroute.ablation.predict_ap import PredCache, load_final_predictions
from src.sigroute.ablation.config import ORDERS, normalize_order, order_benchmark


MetricFn = Callable[[str, str], float]


def _metric(order: str, requested: str) -> tuple[str, MetricFn]:
    name = requested
    if name == "auto":
        name = "exact_match" if order_benchmark(order) == "long" else "rougeL"
    if name == "exact_match":
        return name, lambda prediction, reference: float(exact_match_score(prediction, reference))
    if name == "rougeL":
        return name, lambda prediction, reference: float(rougeL_score(prediction, reference))
    raise ValueError(f"unsupported decoded metric: {requested}")


def _mean_percent(values: Sequence[float]) -> float:
    return 100.0 * float(np.mean(values)) if values else 0.0


def _metric_summary(matrix: Sequence[Sequence[float | None]]) -> dict[str, float]:
    """Match the paper's Cl/Fgt/Fwt/Bwt aggregation on a causal matrix."""

    T = len(matrix)
    final = [float(matrix[T - 1][t]) for t in range(T)]
    fgt = (
        float(
            np.mean(
                [
                    max(float(matrix[r][t]) for r in range(t, T - 1))
                    - float(matrix[T - 1][t])
                    for t in range(T - 1)
                ]
            )
        )
        if T > 1
        else 0.0
    )
    return {
        "AP": float(np.mean(final)),
        "FT": fgt,
        "Fwt": float(np.mean([float(matrix[t][t]) for t in range(T)])),
        "BWT": float(
            np.mean([float(matrix[T - 1][t]) - float(matrix[t][t]) for t in range(T)])
        ),
    }


class ScoredPredictionCache:
    """Memoize per-example decoded scores for each (source task, expert)."""

    def __init__(
        self,
        cache: PredCache,
        references: Mapping[str, Sequence[str]],
        metric_fn: MetricFn,
    ) -> None:
        self.cache = cache
        self.references = references
        self.metric_fn = metric_fn
        self._scores: dict[tuple[str, int], np.ndarray | None] = {}

    def get(self, task: str, expert_idx: int) -> np.ndarray | None:
        key = (task, int(expert_idx))
        if key in self._scores:
            return self._scores[key]
        predictions = self.cache.get(task, int(expert_idx))
        if predictions is None:
            self._scores[key] = None
            return None
        references = self.references[task]
        if len(predictions) != len(references):
            raise ValueError(
                f"prediction/reference mismatch for {task}, expert {expert_idx}: "
                f"{len(predictions)} != {len(references)}"
            )
        scores = np.asarray(
            [self.metric_fn(prediction, reference) for prediction, reference in zip(predictions, references)],
            dtype=np.float64,
        )
        if not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(scores > 1.0):
            raise ValueError(f"decoded scores outside [0,1] for {task}, expert {expert_idx}")
        self._scores[key] = scores
        return scores


def _load_prefix_router(router_run_dir: Path, tasks: Sequence[str], round_idx: int, d: int):
    from src.sigroute.router.router import TBDPENRouter

    current = tasks[round_idx - 1]
    saved = router_run_dir / "outputs" / f"{round_idx}-{current}" / "saved_weights"
    stats = saved / "tbdpen_stats.npz"
    if not stats.is_file():
        raise FileNotFoundError(f"missing causal round-{round_idx} router: {stats}")
    router = TBDPENRouter(d=d, device="cpu", deterministic_inference=True)
    router.load(str(saved))
    actual = [str(task) for task in router.signatures]
    expected = list(tasks[:round_idx])
    if actual != expected:
        raise ValueError(
            f"round-{round_idx} router/task mismatch in {saved}: {actual} != {expected}"
        )
    router.deterministic_inference = True
    return router


def _performance_bounds(
    lower: Sequence[Sequence[float | None]],
    upper: Sequence[Sequence[float | None]],
    complete: bool,
) -> dict[str, object]:
    """Return exact continual metrics or rigorous element-wise bounds."""

    T = len(lower)
    ap_lower = float(np.mean([float(lower[T - 1][t]) for t in range(T)]))
    ap_upper = float(np.mean([float(upper[T - 1][t]) for t in range(T)]))
    if T > 1:
        ft_lower = float(
            np.mean(
                [
                    max(float(lower[r][t]) for r in range(t, T - 1))
                    - float(upper[T - 1][t])
                    for t in range(T - 1)
                ]
            )
        )
        ft_upper = float(
            np.mean(
                [
                    max(float(upper[r][t]) for r in range(t, T - 1))
                    - float(lower[T - 1][t])
                    for t in range(T - 1)
                ]
            )
        )
    else:
        ft_lower = ft_upper = 0.0
    report: dict[str, object] = {
        "complete": bool(complete),
        "bounds": {
            "AP_lower": ap_lower,
            "AP_upper": ap_upper,
            "FT_lower": ft_lower,
            "FT_upper": ft_upper,
        },
    }
    if complete:
        report["exact"] = _metric_summary(lower)
    return report


def analyze_causal_prefixes(
    router_run_dir: Path,
    tasks: Sequence[str],
    embeddings: Mapping[str, np.ndarray],
    scored_cache: ScoredPredictionCache | None,
) -> tuple[dict[str, object], dict[str, object] | None, dict[str, List[int]]]:
    """Audit causal retention and, when possible, decoded AP/FT."""

    T = len(tasks)
    d = int(next(iter(embeddings.values())).shape[1])
    index_of = {task: idx for idx, task in enumerate(tasks)}
    correctness_history: dict[str, list[np.ndarray]] = {task: [] for task in tasks}
    accuracy_history: dict[str, list[float]] = {task: [] for task in tasks}
    final_decisions: dict[str, List[int]] = {}
    captures = recoveries = 0

    lower = [[None for _ in range(T)] for _ in range(T)]
    upper = [[None for _ in range(T)] for _ in range(T)]
    missing_route_pairs: dict[tuple[str, int], int] = defaultdict(int)

    for round_idx in range(1, T + 1):
        router = _load_prefix_router(router_run_dir, tasks, round_idx, d)
        for task in tasks[:round_idx]:
            raw, _ = router.route(np.asarray(embeddings[task], dtype=np.float32))
            routed_tasks = [str(value) for value in np.asarray(raw).tolist()]
            unknown = sorted(set(routed_tasks).difference(index_of))
            if unknown:
                raise ValueError(f"router emitted unknown task ids at round {round_idx}: {unknown}")
            decisions = np.asarray([index_of[value] for value in routed_tasks], dtype=np.int64)
            own = decisions == index_of[task]
            history = correctness_history[task]
            if history:
                captures += int(np.logical_and(history[-1], ~own).sum())
                recoveries += int(np.logical_and(~history[-1], own).sum())
            history.append(own)
            accuracy_history[task].append(float(own.mean()))
            if round_idx == T:
                final_decisions[task] = decisions.tolist()

            if scored_cache is None:
                continue
            hit_lower = hit_upper = 0.0
            for example_idx, expert_idx in enumerate(decisions.tolist()):
                scores = scored_cache.get(task, expert_idx)
                if scores is None:
                    missing_route_pairs[(task, expert_idx)] += 1
                    hit_upper += 1.0
                else:
                    score = float(scores[example_idx])
                    hit_lower += score
                    hit_upper += score
            n = max(1, len(decisions))
            lower[round_idx - 1][index_of[task]] = 100.0 * hit_lower / n
            upper[round_idx - 1][index_of[task]] = 100.0 * hit_upper / n

    per_task = {}
    initial_correct = final_correct = total = 0
    for task in tasks:
        history = correctness_history[task]
        n = len(history[0])
        initial = int(history[0].sum())
        final = int(history[-1].sum())
        initial_correct += initial
        final_correct += final
        total += n
        per_task[task] = {
            "n": n,
            "initial_accuracy": initial / n,
            "final_accuracy": final / n,
            "capture_drop": (initial - final) / n,
            "accuracy_by_seen_round": accuracy_history[task],
        }
    retention = {
        "initial_correct": initial_correct,
        "final_correct": final_correct,
        "total": total,
        "initial_micro_accuracy": initial_correct / max(1, total),
        "final_micro_accuracy": final_correct / max(1, total),
        "own_task_capture_drop": (initial_correct - final_correct) / max(1, total),
        "new_node_capture_transitions": captures,
        "recovery_transitions": recoveries,
        "monotonicity_check": "PASS" if recoveries == 0 else "FAIL",
        "note": (
            "This is task-ID own-task retention, not performance FT. Frozen old scores "
            "do not imply monotone decoded task performance."
        ),
        "per_task": per_task,
    }

    performance = None
    if scored_cache is not None:
        missing = [
            {
                "task": task,
                "expert_idx": expert,
                "affected_route_lookups": count,
                "full_task_generations_needed": len(embeddings[task]),
            }
            for (task, expert), count in sorted(
                missing_route_pairs.items(), key=lambda item: (-item[1], item[0])
            )
        ]
        performance = _performance_bounds(lower, upper, complete=not missing)
        performance["missing_prediction_pairs"] = missing
        performance["matrix_lower"] = lower
        performance["matrix_upper"] = upper
    return retention, performance, final_decisions


def final_direction_report(tasks: Sequence[str], decisions: Mapping[str, Sequence[int]]) -> dict[str, object]:
    index_of = {task: idx for idx, task in enumerate(tasks)}
    per_task: dict[str, dict[str, int]] = {}
    correct = new_to_old = old_to_new = 0
    for task in tasks:
        own = index_of[task]
        counts = {"correct": 0, "new_query_to_older_expert": 0, "old_query_to_newer_expert": 0}
        for expert in decisions[task]:
            if expert == own:
                counts["correct"] += 1
                correct += 1
            elif expert < own:
                counts["new_query_to_older_expert"] += 1
                new_to_old += 1
            else:
                counts["old_query_to_newer_expert"] += 1
                old_to_new += 1
        per_task[task] = counts
    total = correct + new_to_old + old_to_new
    errors = new_to_old + old_to_new
    return {
        "correct": correct,
        "errors": errors,
        "total": total,
        "routing_accuracy": correct / max(1, total),
        "new_query_to_older_expert": new_to_old,
        "old_query_to_newer_expert": old_to_new,
        "new_to_old_fraction_of_errors": new_to_old / max(1, errors),
        "old_to_new_fraction_of_errors": old_to_new / max(1, errors),
        "interpretation": {
            "new_query_to_older_expert": "observed-regret/current-task term can address this direction",
            "old_query_to_newer_expert": "new-node capture/stability term can address this direction",
        },
        "per_task": per_task,
    }


def decoded_regret_report(
    tasks: Sequence[str],
    decisions: Mapping[str, Sequence[int]],
    scored_cache: ScoredPredictionCache,
    epsilon: float = 1e-12,
) -> dict[str, object]:
    """Classify final task-ID errors by decoded loss(routed)-loss(own)."""

    index_of = {task: idx for idx, task in enumerate(tasks)}
    counts = {"harmful": 0, "neutral": 0, "beneficial": 0, "unscored": 0}
    by_direction = {
        "new_query_to_older_expert": dict(counts),
        "old_query_to_newer_expert": dict(counts),
    }
    regrets: list[float] = []
    pair_rows: dict[tuple[str, int], dict[str, object]] = {}
    missing: dict[tuple[str, int], int] = defaultdict(int)

    for task in tasks:
        own_idx = index_of[task]
        own_scores = scored_cache.get(task, own_idx)
        for example_idx, expert_idx in enumerate(decisions[task]):
            if expert_idx == own_idx:
                continue
            direction = (
                "new_query_to_older_expert" if expert_idx < own_idx else "old_query_to_newer_expert"
            )
            routed_scores = scored_cache.get(task, int(expert_idx))
            if own_scores is None or routed_scores is None:
                counts["unscored"] += 1
                by_direction[direction]["unscored"] += 1
                if own_scores is None:
                    missing[(task, own_idx)] += 1
                if routed_scores is None:
                    missing[(task, int(expert_idx))] += 1
                continue

            # For loss=1-decoded_score, routed loss - own loss = own score-routed score.
            regret = float(own_scores[example_idx] - routed_scores[example_idx])
            regrets.append(regret)
            if regret > epsilon:
                label = "harmful"
            elif regret < -epsilon:
                label = "beneficial"
            else:
                label = "neutral"
            counts[label] += 1
            by_direction[direction][label] += 1
            key = (task, int(expert_idx))
            if key not in pair_rows:
                pair_rows[key] = {
                    "source_task": task,
                    "routed_expert_idx": int(expert_idx),
                    "direction": direction,
                    "n": 0,
                    "harmful": 0,
                    "neutral": 0,
                    "beneficial": 0,
                    "regret_sum": 0.0,
                }
            row = pair_rows[key]
            row["n"] = int(row["n"]) + 1
            row[label] = int(row[label]) + 1
            row["regret_sum"] = float(row["regret_sum"]) + regret

    pair_breakdown = []
    for row in pair_rows.values():
        n = max(1, int(row["n"]))
        row["mean_regret"] = float(row.pop("regret_sum")) / n
        pair_breakdown.append(row)
    pair_breakdown.sort(key=lambda row: (-int(row["harmful"]), -int(row["n"])))
    scored = len(regrets)
    result: dict[str, object] = {
        **counts,
        "scored_errors": scored,
        "coverage": scored / max(1, scored + counts["unscored"]),
        "harmful_fraction_of_scored_errors": counts["harmful"] / max(1, scored),
        "neutral_fraction_of_scored_errors": counts["neutral"] / max(1, scored),
        "beneficial_fraction_of_scored_errors": counts["beneficial"] / max(1, scored),
        "mean_routed_regret": float(np.mean(regrets)) if regrets else None,
        "positive_regret_mass": float(sum(max(value, 0.0) for value in regrets)),
        "negative_regret_mass": float(sum(min(value, 0.0) for value in regrets)),
        "by_direction": by_direction,
        "pair_breakdown": pair_breakdown,
        "missing_prediction_pairs": [
            {"task": task, "expert_idx": expert, "affected_errors": count}
            for (task, expert), count in sorted(missing.items(), key=lambda item: -item[1])
        ],
        "definition": "decoded regret = loss(routed expert) - loss(own-task expert)",
    }
    return result


def decoded_oracle_report(
    tasks: Sequence[str],
    scored_cache: ScoredPredictionCache,
    candidate_experts: Callable[[int, int], Iterable[int]],
    references: Mapping[str, Sequence[str]],
) -> dict[str, object]:
    """Per-example best-expert oracle with explicit cache-missing bounds."""

    T = len(tasks)
    per_task: dict[str, dict[str, object]] = {}
    missing_pairs: list[dict[str, object]] = []
    task_lower: list[float] = []
    task_upper: list[float] = []
    complete = True
    for task_idx, task in enumerate(tasks):
        n = len(references[task])
        best = np.zeros(n, dtype=np.float64)
        missing: list[int] = []
        candidates = list(candidate_experts(task_idx, T))
        for expert_idx in candidates:
            scores = scored_cache.get(task, expert_idx)
            if scores is None:
                missing.append(expert_idx)
            else:
                best = np.maximum(best, scores)
        upper = best.copy()
        if missing:
            complete = False
            upper[best < 1.0] = 1.0
            improvable = int((best < 1.0).sum())
            for expert_idx in missing:
                missing_pairs.append(
                    {
                        "task": task,
                        "expert_idx": expert_idx,
                        "full_task_generations_needed": n,
                        "examples_not_already_at_metric_one": improvable,
                    }
                )
        lower_value = _mean_percent(best.tolist())
        upper_value = _mean_percent(upper.tolist())
        task_lower.append(lower_value)
        task_upper.append(upper_value)
        per_task[task] = {
            "n": n,
            "candidate_experts": candidates,
            "missing_experts": missing,
            "score_lower": lower_value,
            "score_upper": upper_value,
        }
    lower_ap = float(np.mean(task_lower))
    upper_ap = float(np.mean(task_upper))
    return {
        "complete": complete,
        "AP_lower": lower_ap,
        "AP_upper": upper_ap,
        "AP_exact": lower_ap if complete else None,
        "per_task": per_task,
        "missing_prediction_pairs": missing_pairs,
    }


def route_vs_own_oracle_report(
    tasks: Sequence[str],
    decisions: Mapping[str, Sequence[int]],
    scored_cache: ScoredPredictionCache,
    references: Mapping[str, Sequence[str]],
) -> dict[str, object]:
    """Best of the statistical route and own expert for each test example.

    Cross-evaluating the statistical router materializes exactly these cache
    pairs, so this is the cheapest useful lower-bound oracle.  Its headroom is
    the AP value currently lost to positive decoded regret, without assuming
    that every task-ID error is harmful.
    """

    index_of = {task: idx for idx, task in enumerate(tasks)}
    per_task: dict[str, dict[str, object]] = {}
    task_lower: list[float] = []
    task_upper: list[float] = []
    missing: dict[tuple[str, int], int] = defaultdict(int)
    complete = True
    for task in tasks:
        n = len(references[task])
        own_idx = index_of[task]
        own_scores = scored_cache.get(task, own_idx)
        lower = np.zeros(n, dtype=np.float64)
        upper = np.ones(n, dtype=np.float64)
        for example_idx, expert_idx in enumerate(decisions[task]):
            routed_scores = scored_cache.get(task, int(expert_idx))
            available: list[float] = []
            if own_scores is not None:
                available.append(float(own_scores[example_idx]))
            else:
                missing[(task, own_idx)] += 1
            if routed_scores is not None:
                available.append(float(routed_scores[example_idx]))
            else:
                missing[(task, int(expert_idx))] += 1
            if available:
                lower[example_idx] = max(available)
            if own_scores is not None and routed_scores is not None:
                upper[example_idx] = lower[example_idx]
            else:
                complete = False
        lower_value = _mean_percent(lower.tolist())
        upper_value = _mean_percent(upper.tolist())
        task_lower.append(lower_value)
        task_upper.append(upper_value)
        per_task[task] = {
            "n": n,
            "score_lower": lower_value,
            "score_upper": upper_value,
        }
    lower_ap = float(np.mean(task_lower))
    upper_ap = float(np.mean(task_upper))
    return {
        "complete": complete,
        "AP_lower": lower_ap,
        "AP_upper": upper_ap,
        "AP_exact": lower_ap if complete else None,
        "per_task": per_task,
        "missing_prediction_pairs": [
            {"task": task, "expert_idx": expert, "affected_examples": count}
            for (task, expert), count in sorted(missing.items(), key=lambda item: -item[1])
        ],
        "interpretation": "per-example best of statistical route and own-task expert",
    }


def decide_oracle_gate(
    routed_ap: Mapping[str, float],
    route_own_oracle: Mapping[str, object],
    prefix_oracle: Mapping[str, object],
    full_oracle: Mapping[str, object],
    threshold: float,
) -> dict[str, object]:
    routed_lower = float(routed_ap["lower"])
    routed_upper = float(routed_ap["upper"])
    prefix_min = float(prefix_oracle["AP_lower"]) - routed_upper
    prefix_max = float(prefix_oracle["AP_upper"]) - routed_lower
    full_min = float(full_oracle["AP_lower"]) - routed_upper
    full_max = float(full_oracle["AP_upper"]) - routed_lower
    route_own_min = float(route_own_oracle["AP_lower"]) - routed_upper
    route_own_max = float(route_own_oracle["AP_upper"]) - routed_lower

    if full_max < threshold:
        status = "FAIL_NO_DECODED_HEADROOM"
    elif route_own_min >= threshold:
        status = "PASS_ROUTE_VS_OWN_HEADROOM"
    elif prefix_min >= threshold:
        status = "PASS_HEADROOM"
    elif bool(prefix_oracle["complete"]) and routed_lower == routed_upper:
        status = "FAIL_OBSERVED_PREFIX_HEADROOM"
    else:
        status = "INCOMPLETE_NEEDS_CACHE_TOPUP"
    return {
        "status": status,
        "threshold_AP_points": threshold,
        "route_vs_own_headroom_lower": route_own_min,
        "route_vs_own_headroom_upper": route_own_max,
        "observed_prefix_headroom_lower": prefix_min,
        "observed_prefix_headroom_upper": prefix_max,
        "full_oracle_headroom_lower": full_min,
        "full_oracle_headroom_upper": full_max,
        "next_step": (
            "build held-out dev regret cache and test a simple linear tilt probe"
            if status in {"PASS_ROUTE_VS_OWN_HEADROOM", "PASS_HEADROOM"}
            else "top up listed prediction pairs before deciding"
            if status == "INCOMPLETE_NEEDS_CACHE_TOPUP"
            else "do not implement the learned O-CRG router on this order"
        ),
    }


def _write_report(path: str, report: Mapping[str, object]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _print_missing(title: str, rows: Sequence[Mapping[str, object]], limit: int) -> None:
    if not rows:
        return
    print(f"[routing-gate] {title}: {len(rows)} missing (task,expert) pairs")
    for row in rows[:limit]:
        print(f"    {row['task']} -> expert_{row['expert_idx']}")
    if len(rows) > limit:
        print(f"    ... and {len(rows) - limit} more")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", required=True)
    ap.add_argument("--router-run-dir", required=True, type=Path)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument(
        "--run-dir",
        default=None,
        help="completed frozen-expert run containing final predictions and outputs/pred_cache",
    )
    ap.add_argument("--metric", choices=("auto", "exact_match", "rougeL"), default="auto")
    ap.add_argument("--headroom-threshold", type=float, default=0.10, help="AP percentage points")
    ap.add_argument("--reference-errors", type=int, default=None, help="optional shipped-router count to reconcile")
    ap.add_argument("--max-missing-print", type=int, default=12)
    ap.add_argument("--out", default=None)
    return ap


def main() -> None:
    args = parser().parse_args()
    order = normalize_order(args.order)
    tasks = list(ORDERS[order])
    metric_name, metric_fn = _metric(order, args.metric)
    embeddings = _load_embeddings(args.emb_dir, tasks, "test")

    references: dict[str, list[str]] | None = None
    scored_cache: ScoredPredictionCache | None = None
    expert_preflight_error: str | None = None
    full_run_report: dict[str, object] | None = None
    if args.run_dir:
        try:
            grouped = load_final_predictions(args.run_dir, tasks)
            references = {task: [row["label"] for row in grouped[task]] for task in tasks}
            for task in tasks:
                if len(references[task]) != len(embeddings[task]):
                    raise ValueError(
                        f"test alignment mismatch for {task}: {len(references[task])} labels vs "
                        f"{len(embeddings[task])} embeddings"
                    )
            expected = {task: len(references[task]) for task in tasks}
            scored_cache = ScoredPredictionCache(PredCache(args.run_dir, expected), references, metric_fn)
            per_task_full = {}
            for task in tasks:
                values = [
                    metric_fn(row["prediction"], row["label"])
                    for row in grouped[task]
                ]
                per_task_full[task] = _mean_percent(values)
            full_run_report = {
                "AP": float(np.mean(list(per_task_full.values()))),
                "per_task": per_task_full,
            }
        except (FileNotFoundError, KeyError, ValueError) as exc:
            expert_preflight_error = str(exc)
            print(f"[routing-gate] WARNING: expert-side audit unavailable: {exc}", flush=True)

    retention, performance, decisions = analyze_causal_prefixes(
        args.router_run_dir, tasks, embeddings, scored_cache
    )
    direction = final_direction_report(tasks, decisions)
    report: dict[str, object] = {
        "order": order,
        "router_run_dir": str(args.router_run_dir.resolve()),
        "expert_run_dir": str(Path(args.run_dir).resolve()) if args.run_dir else None,
        "decoded_metric": metric_name,
        "routing": direction,
        "causal_own_task_retention": retention,
        "performance": performance,
        "full_run_reference": full_run_report,
        "expert_preflight_error": expert_preflight_error,
    }
    if args.reference_errors is not None:
        report["reference_error_reconciliation"] = {
            "reference_errors": args.reference_errors,
            "statistical_router_errors": direction["errors"],
            "reference_minus_statistical": args.reference_errors - int(direction["errors"]),
        }

    print(
        f"[routing-gate] FINAL routing={100.0 * float(direction['routing_accuracy']):.4f}% "
        f"errors={direction['errors']}/{direction['total']}",
        flush=True,
    )
    print(
        "[routing-gate] direction: "
        f"new-query->older={direction['new_query_to_older_expert']}, "
        f"old-query->newer={direction['old_query_to_newer_expert']}",
        flush=True,
    )
    print(
        f"[routing-gate] own-task retention drop={100.0 * float(retention['own_task_capture_drop']):.4f}pp, "
        f"captures={retention['new_node_capture_transitions']}, "
        f"recoveries={retention['recovery_transitions']} "
        f"[{retention['monotonicity_check']}]",
        flush=True,
    )
    if args.reference_errors is not None:
        print(
            f"[routing-gate] reconcile errors: shipped/reference={args.reference_errors}, "
            f"statistical={direction['errors']}, "
            f"removed={args.reference_errors - int(direction['errors'])}",
            flush=True,
        )

    if scored_cache is not None and references is not None and performance is not None:
        regret = decoded_regret_report(tasks, decisions, scored_cache)
        task_id_oracle = decoded_oracle_report(
            tasks, scored_cache, lambda task_idx, _T: (task_idx,), references
        )
        route_own_oracle = route_vs_own_oracle_report(
            tasks, decisions, scored_cache, references
        )
        prefix_oracle = decoded_oracle_report(
            tasks, scored_cache, lambda task_idx, _T: range(task_idx + 1), references
        )
        full_oracle = decoded_oracle_report(
            tasks, scored_cache, lambda _task_idx, T: range(T), references
        )
        bounds = performance["bounds"]
        routed_ap = {"lower": float(bounds["AP_lower"]), "upper": float(bounds["AP_upper"])}
        gate = decide_oracle_gate(
            routed_ap, route_own_oracle, prefix_oracle, full_oracle, args.headroom_threshold
        )
        report.update(
            {
                "decoded_regret": regret,
                "oracles": {
                    "task_id": task_id_oracle,
                    "route_vs_own": route_own_oracle,
                    "observed_arrival_prefix": prefix_oracle,
                    "full_cost": full_oracle,
                },
                "oracle_gate": gate,
            }
        )
        if performance["complete"]:
            exact = performance["exact"]
            print(
                f"[routing-gate] statistical router: AP={exact['AP']:.4f} "
                f"FT={exact['FT']:.4f} Fwt={exact['Fwt']:.4f} BWT={exact['BWT']:.4f}",
                flush=True,
            )
        else:
            print(
                f"[routing-gate] statistical router bounds: AP=[{bounds['AP_lower']:.4f}, "
                f"{bounds['AP_upper']:.4f}], FT=[{bounds['FT_lower']:.4f}, "
                f"{bounds['FT_upper']:.4f}]",
                flush=True,
            )
        print(
            f"[routing-gate] decoded regret errors: harmful={regret['harmful']} "
            f"neutral={regret['neutral']} beneficial={regret['beneficial']} "
            f"unscored={regret['unscored']}",
            flush=True,
        )
        print(
            f"[routing-gate] task-ID oracle AP=[{task_id_oracle['AP_lower']:.4f}, "
            f"{task_id_oracle['AP_upper']:.4f}]; "
            f"route-vs-own AP=[{route_own_oracle['AP_lower']:.4f}, "
            f"{route_own_oracle['AP_upper']:.4f}]; "
            f"observed-prefix oracle AP=[{prefix_oracle['AP_lower']:.4f}, "
            f"{prefix_oracle['AP_upper']:.4f}]; full oracle AP=[{full_oracle['AP_lower']:.4f}, "
            f"{full_oracle['AP_upper']:.4f}]",
            flush=True,
        )
        print(
            f"[routing-gate] ORACLE GATE={gate['status']} "
            f"(threshold={gate['threshold_AP_points']:.3f} AP points)",
            flush=True,
        )
        _print_missing(
            "routed AP/FT",
            performance["missing_prediction_pairs"],
            args.max_missing_print,
        )
        _print_missing(
            "decoded regret",
            regret["missing_prediction_pairs"],
            args.max_missing_print,
        )
        _print_missing(
            "route-vs-own oracle",
            route_own_oracle["missing_prediction_pairs"],
            args.max_missing_print,
        )
        _print_missing(
            "observed-prefix oracle",
            prefix_oracle["missing_prediction_pairs"],
            args.max_missing_print,
        )
        _print_missing(
            "full oracle",
            full_oracle["missing_prediction_pairs"],
            args.max_missing_print,
        )
    else:
        report["oracle_gate"] = {
            "status": "INCOMPLETE_MISSING_EXPERT_CACHE",
            "next_step": "provide a completed --run-dir; routing-only results above remain valid",
        }
        print(
            "[routing-gate] AP/FT, decoded regret and oracle gate unavailable; "
            "routing-only score above is valid.",
            flush=True,
        )

    if args.out:
        _write_report(args.out, report)
        print(f"[routing-gate] wrote {args.out}", flush=True)
    print("\n[routing-gate] ===== READY-TO-COPY =====", flush=True)
    compact = {
        "order": order,
        "routing_accuracy_percent": 100.0 * float(direction["routing_accuracy"]),
        "routing_errors": direction["errors"],
        "new_query_to_older_expert": direction["new_query_to_older_expert"],
        "old_query_to_newer_expert": direction["old_query_to_newer_expert"],
        "own_task_capture_drop_percent": 100.0 * float(retention["own_task_capture_drop"]),
        "performance": performance["exact"] if performance and performance["complete"] else (
            performance["bounds"] if performance else None
        ),
        "decoded_regret": (
            {
                key: report["decoded_regret"][key]
                for key in ("harmful", "neutral", "beneficial", "unscored", "mean_routed_regret")
            }
            if "decoded_regret" in report
            else None
        ),
        "oracle_gate": report["oracle_gate"],
    }
    print(json.dumps(compact, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
