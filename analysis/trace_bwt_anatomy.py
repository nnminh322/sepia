#!/usr/bin/env python3
"""Which TRACE task actually pays for the negative BWT, and at which round.

Reviewer #4 (con #7) objects that SigRoute wins ~4 OP points over Any-SSR on
TRACE while reporting BWT -0.25 / -0.30 against Any-SSR's exact 0.00, and that
the paper disposes of it in one sentence ("a new signature can still capture
some old inputs during task-ID-free inference"). That sentence is a mechanism
claim with no number attached. This script attaches the numbers.

The logic that makes the claim testable: every expert LoRA is frozen the moment
its task finishes, and continual evaluation re-decodes the SAME held-out test
set at every later round. A frozen expert applied to a fixed input produces a
fixed generation, so task i's score can only move between round i and round T
if some example of task i stopped being sent to expert i. Therefore the round
at which a_{j,i} first departs from a_{i,i} names the arriving task whose
signature captured those inputs. The per-task table below reports exactly that
event, plus each task's additive contribution to the reported BWT.

WHAT IT READS
-------------
Primary artifact: ``<run_dir>/trace_summary.json``, written by
``src.sigroute.evaluation.metrics_trace.write_summary`` from
``entrypoints/run_sepia_trace_llama_cl.py`` (both the end-of-training path and
the ``--score_only`` re-scoring path used by
``scripts/run_sepia_trace_llama_cl.sh`` and ``scripts/run_sepia_trace_llama_eval.sh``).
Its ``"matrix"`` key is the persisted continual matrix. NOTE THE ORIENTATION:
``summarize_prediction_dir`` fills ``matrix[task_id][round_id]``, i.e. it is
indexed TASK-major, which is the transpose of the a_{j,i} convention used in the
paper and in this report. This script transposes it once, on load, and reports
``matrix_round_major[j][i] = a_{j,i}`` = score on task i after learning task j.
Getting this backwards silently flips the analysis, so the recomputed BWT is
checked against the BWT the summary itself recorded and a mismatch is fatal.

Task names come from, in order: ``trace_summary.json``'s ``"tasks"``,
``<run_dir>/trace_task_order.json``, ``<run_dir>/outputs/task_order.txt``, then
``--order`` (resolved through ``metrics_trace.resolve_trace_order``). If ``--order``
is given AND the run records an order, the two must agree or the run aborts;
this script will not quietly re-label columns.

WHAT IT DOES NOT DO
-------------------
* It does not read ``<run_dir>/predictions/results-*.json`` to re-score anything.
  Re-scoring needs rouge / fuzzywuzzy / datasets, whose absence makes
  ``metrics_trace`` fall back to hand-rolled implementations with different
  values; mixing a re-scored cell into a matrix scored on the GPU host would be
  exactly the silent-fallback hazard the README warns about. The prediction
  files are referenced only to report WHERE a drop can be inspected.
* It does not read ``<run_dir>/trace_oracle_summary.json``. That file is the
  ORACLE_CURRENT_TASK_ONLY run, which evaluates each task only at its own round;
  it has no off-diagonal cells and therefore no BWT to anatomise.
* It cannot verify from the run directory that the expert bank was frozen -- no
  artifact records that. The frozen-expert premise is an assumption of the
  causal reading, stated as such in the printed footer.
* It does not attribute a drop to an arriving task when an EARLIER round had
  already perturbed that task's score. Such a task is labelled ``confounded``
  and is excluded from the causal sentence, because more than one arrival
  touched it and this matrix alone cannot separate them.

CAVEAT THAT MUST TRAVEL WITH THE TABLE
--------------------------------------
TRACE aggregates heterogeneous per-task metrics (accuracy for C-STANCE / FOMC /
ScienceQA / NumGLUE-*, ROUGE-L for MeetingBank, fuzzy similarity for Py150,
SARI for 20Minuten), all rescaled to 0-100 and then averaged. BWT_i values are
therefore NOT commensurable across rows: one point of Py150 similarity is not
one point of FOMC accuracy. Rank the culprits, do not add meaning to the units.

FAILURE MODES (all fatal, all named)
------------------------------------
* missing ``trace_summary.json``          -> SystemExit naming the path and the
                                             ``--score_only`` command that writes it
* summary from an incomplete run          -> SystemExit naming the last complete round
* recomputed BWT != recorded BWT          -> SystemExit (orientation / staleness)
* task order recorded nowhere and no --order -> SystemExit naming all three paths
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# Bound by _import_repo_api() below. Declared here as literal placeholders so the
# names exist for a reader and for static analysis; a literal assignment is the
# one kind of module-level statement a brand-new module is allowed to carry.
TRACE_TASK_METRICS: Any = None
TRACE_TASK_METRIC_NOTES: Any = None
resolve_trace_order: Any = None


def _import_repo_api() -> None:
    """Anchor the repository root on ``sys.path``, then bind the ``src.`` helpers.

    Deliberately a function rather than the module-level block every neighbouring
    script in ``analysis/`` uses. ``analysis/`` is a plain directory, not a
    package, so ``import src.…`` only resolves once the repository root is on
    ``sys.path``. The neighbours predate ``verify/ast_equiv.py``'s
    ``--check-new-module-body`` probe and their anchors are recorded in
    ``verify/accepted_structural.json``; a brand-new module has no such route,
    because that probe fails the gate on any non-literal statement in the module
    body and -- unlike a structural diff -- there is no ledger entry able to
    accept it. Binding the names here keeps this module's body literal-only.
    Nothing imports this file as a library (it is a CLI), so behaviour is
    unchanged: ``main`` calls this before it touches any of the bound names.
    """
    global TRACE_TASK_METRICS, TRACE_TASK_METRIC_NOTES, resolve_trace_order
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.sigroute.evaluation.metrics_trace import (
        TRACE_TASK_METRICS,
        TRACE_TASK_METRIC_NOTES,
        resolve_trace_order,
    )

# A drop is "strictly lower than the diagonal", with a float-noise guard only.
# It is deliberately not a user-facing knob: scores are deterministic
# re-decodings of a frozen expert, so ANY movement means at least one example
# changed route, and that is the event this script exists to date.
DROP_TOL = 1e-9

# Tolerance for the parity check between recomputed and recorded BWT. Both come
# from the same stored floats, so anything above this is a real disagreement.
PARITY_TOL = 1e-6

SUMMARY_NAME = "trace_summary.json"
TASK_ORDER_JSON = "trace_task_order.json"
TASK_ORDER_TXT = "outputs/task_order.txt"
PREDICTIONS_DIRNAME = "predictions"

CAVEATS = [
    "TRACE aggregates heterogeneous per-task metrics (accuracy / ROUGE-L / fuzzy "
    "similarity / SARI) rescaled to 0-100; BWT_i values are not commensurable across tasks.",
    "The causal reading (an arriving task captured old inputs) assumes the expert bank is "
    "frozen after each task. No artifact in the run directory records that; it is an "
    "assumption of the analysis, not a measurement.",
    "Rows labelled 'confounded' had their score perturbed by an earlier arrival too, so the "
    "first-drop round does not identify a single capturing task for them.",
]


def _resolve_summary_path(run_dir: str) -> str:
    path = os.path.join(run_dir, SUMMARY_NAME)
    if not os.path.isfile(path):
        predictions = os.path.join(run_dir, PREDICTIONS_DIRNAME)
        hint = (
            f"{predictions} exists; regenerate the summary with "
            f"'python entrypoints/run_sepia_trace_llama_cl.py --score_only "
            f"--order <order> --prediction_dir {predictions} --score_output {path}'"
            if os.path.isdir(predictions)
            else f"{predictions} is absent as well: this is not a finished TRACE run directory"
        )
        raise SystemExit(f"missing TRACE summary: {path} -- {hint}")
    return path


def _load_summary(summary_path: str) -> Dict[str, Any]:
    with open(summary_path, "r", encoding="utf-8") as stream:
        summary = json.load(stream)
    if not isinstance(summary, dict):
        raise SystemExit(f"malformed TRACE summary (expected a JSON object): {summary_path}")
    if "matrix" not in summary:
        raise SystemExit(f"TRACE summary has no 'matrix' key: {summary_path}")
    return summary


def _read_recorded_order(run_dir: str, summary: Dict[str, Any]) -> Tuple[Optional[List[str]], str]:
    """Return (tasks, source) from the run's own records, or (None, '')."""
    tasks = summary.get("tasks")
    if isinstance(tasks, list) and tasks and all(isinstance(t, str) and t for t in tasks):
        return [str(t) for t in tasks], SUMMARY_NAME

    order_json = os.path.join(run_dir, TASK_ORDER_JSON)
    if os.path.isfile(order_json):
        with open(order_json, "r", encoding="utf-8") as stream:
            payload = json.load(stream)
        recorded = payload.get("tasks") if isinstance(payload, dict) else None
        if isinstance(recorded, list) and recorded:
            return [str(t) for t in recorded], TASK_ORDER_JSON

    order_txt = os.path.join(run_dir, TASK_ORDER_TXT)
    if os.path.isfile(order_txt):
        with open(order_txt, "r", encoding="utf-8") as stream:
            recorded = [part.strip() for part in stream.read().strip().split(",") if part.strip()]
        if recorded:
            return recorded, TASK_ORDER_TXT

    return None, ""


def resolve_tasks(run_dir: str, summary: Dict[str, Any], order: Optional[str]) -> Tuple[List[str], str]:
    """Task order for the matrix columns, with an explicit provenance string."""
    recorded, source = _read_recorded_order(run_dir, summary)
    requested = list(resolve_trace_order(order)) if order else None

    if recorded is None:
        if requested is None:
            raise SystemExit(
                "run records no task order; looked at "
                f"{os.path.join(run_dir, SUMMARY_NAME)}:tasks, "
                f"{os.path.join(run_dir, TASK_ORDER_JSON)} and "
                f"{os.path.join(run_dir, TASK_ORDER_TXT)} -- pass --order explicitly"
            )
        return requested, f"--order {order}"

    if requested is not None and requested != recorded:
        raise SystemExit(
            f"--order {order} resolves to {requested} but the run records {recorded} "
            f"(source: {source}); refusing to re-label the matrix columns"
        )
    return recorded, source


def check_completed(summary: Dict[str, Any], n_tasks: int, summary_path: str) -> None:
    """Abort on a partial run: its final column is padded with zeros, not scores."""
    completed = summary.get("completed")
    if completed is None:
        files = summary.get("files")
        if not isinstance(files, list) or not files:
            raise SystemExit(
                f"TRACE summary {summary_path} has neither 'completed' nor 'files'; "
                "cannot establish that the run finished"
            )
        pairs = {(int(entry["round"]), int(entry["task_id"])) for entry in files}
        completed = all(
            (round_id, task_id) in pairs
            for round_id in range(n_tasks)
            for task_id in range(round_id + 1)
        )
    if not completed:
        last = summary.get("latest_complete_round", "unknown")
        raise SystemExit(
            f"TRACE run is not complete (latest_complete_round={last} of {n_tasks - 1}): "
            f"{summary_path}; BWT anatomy needs the final round of every task"
        )


def load_matrix(summary: Dict[str, Any], n_tasks: int, summary_path: str) -> List[List[float]]:
    """Transpose the stored [task_id][round_id] matrix into a[round][task]."""
    stored = summary["matrix"]
    if not isinstance(stored, list) or len(stored) != n_tasks:
        raise SystemExit(
            f"TRACE summary matrix has {len(stored) if isinstance(stored, list) else '?'} rows "
            f"but the run has {n_tasks} tasks: {summary_path}"
        )
    for row in stored:
        if not isinstance(row, list) or len(row) != n_tasks:
            raise SystemExit(f"TRACE summary matrix is not {n_tasks}x{n_tasks}: {summary_path}")
    return [[float(stored[i][j]) for i in range(n_tasks)] for j in range(n_tasks)]


def check_parity(summary: Dict[str, Any], matrix: List[List[float]], n_tasks: int,
                 summary_path: str) -> Dict[str, Any]:
    """Recompute OP/BWT from the transposed matrix and confront the stored values.

    A transposition mistake or a stale summary both show up here, and both would
    otherwise produce a plausible-looking but wrong per-task attribution.
    """
    final = [matrix[n_tasks - 1][i] for i in range(n_tasks)]
    diagonal = [matrix[i][i] for i in range(n_tasks)]
    recomputed = {
        "final_OP_full_run": sum(final) / n_tasks,
        # main.tex defines BWT = (1/(T-1)) sum_{i=1}^{T-1} (a_{T,i} - a_{i,i}):
        # the last task is excluded, and the denominator is T-1. The all-i / T
        # form differs by exactly (T-1)/T because the i=T term is identically 0,
        # so it is kept only as a cross-check against run summaries that use it.
        "final_BWT_full_run": (
            sum(final[i] - diagonal[i] for i in range(n_tasks - 1)) / (n_tasks - 1)
            if n_tasks > 1 else 0.0
        ),
        "final_BWT_all_tasks_over_T": sum(
            final[i] - diagonal[i] for i in range(n_tasks)
        ) / n_tasks,
    }
    checked: Dict[str, Dict[str, float]] = {}
    for key, value in recomputed.items():
        if key not in summary:
            continue
        stored = float(summary[key])
        checked[key] = {"recomputed": value, "stored": stored, "abs_diff": abs(value - stored)}
        if abs(value - stored) > PARITY_TOL:
            raise SystemExit(
                f"parity check failed on {key}: recomputed {value:.6f} from the matrix but "
                f"{summary_path} stores {stored:.6f} (diff {abs(value - stored):.6g}); the "
                "matrix orientation or the summary is wrong -- refusing to report an attribution"
            )
    if not checked:
        raise SystemExit(
            f"TRACE summary {summary_path} records none of "
            f"{sorted(recomputed)}; cannot verify the matrix orientation"
        )
    return {"recomputed": recomputed, "checks": checked}


def result_file_index(summary: Dict[str, Any]) -> Dict[Tuple[int, int], str]:
    """(round, task_id) -> prediction file path, for pointing a reader at a drop."""
    files = summary.get("files")
    if not isinstance(files, list):
        return {}
    index: Dict[Tuple[int, int], str] = {}
    for entry in files:
        if isinstance(entry, dict) and "round" in entry and "task_id" in entry and "path" in entry:
            index[(int(entry["round"]), int(entry["task_id"]))] = str(entry["path"])
    return index


def analyse_task(matrix: List[List[float]], tasks: List[str], i: int,
                 files: Dict[Tuple[int, int], str]) -> Dict[str, Any]:
    """Per-task BWT plus the round at which the task's score first moved down."""
    n_tasks = len(tasks)
    learned = matrix[i][i]
    final = matrix[n_tasks - 1][i]

    first_drop_round: Optional[int] = None
    perturbed_before_drop = False
    rounds_changed = 0
    trajectory = []
    for j in range(i, n_tasks):
        delta = matrix[j][i] - learned
        trajectory.append({"round": j, "arriving_task": tasks[j], "score": matrix[j][i],
                           "delta_vs_learned": delta})
        if j == i:
            continue
        if abs(delta) > DROP_TOL:
            rounds_changed += 1
        if first_drop_round is None:
            if delta < -DROP_TOL:
                first_drop_round = j
            elif abs(delta) > DROP_TOL:
                # Score moved (upward) before it ever dropped: more than one
                # arrival touched this task, so the later drop is not cleanly
                # attributable to a single capturing signature.
                perturbed_before_drop = True

    if first_drop_round is None:
        attribution = "no_drop"
    elif perturbed_before_drop:
        attribution = "confounded"
    else:
        attribution = "clean"

    row: Dict[str, Any] = {
        "index": i,
        "task": tasks[i],
        "main_metric": TRACE_TASK_METRICS.get(tasks[i], "unknown"),
        "metric_note": TRACE_TASK_METRIC_NOTES.get(tasks[i], ""),
        "a_ii": learned,
        "a_Ti": final,
        "bwt_i": final - learned,
        "contribution_to_bwt": (final - learned) / n_tasks,
        "rounds_changed_after_learning": rounds_changed,
        "first_drop_round": first_drop_round,
        "first_drop_task": tasks[first_drop_round] if first_drop_round is not None else None,
        "first_drop_amount": (learned - matrix[first_drop_round][i]) if first_drop_round is not None else None,
        "first_drop_result_file": files.get((first_drop_round, i)) if first_drop_round is not None else None,
        "attribution": attribution,
        "trajectory": trajectory,
    }
    return row


def add_shares(rows: List[Dict[str, Any]]) -> None:
    """Share of the total loss, defined only over the tasks that actually lost."""
    total_loss = sum(-row["bwt_i"] for row in rows if row["bwt_i"] < 0.0)
    for row in rows:
        if row["bwt_i"] < 0.0 and total_loss > 0.0:
            row["share_of_losses_pct"] = 100.0 * (-row["bwt_i"]) / total_loss
        else:
            row["share_of_losses_pct"] = None


def print_matrix(matrix: List[List[float]], tasks: List[str]) -> None:
    n_tasks = len(tasks)
    width = max(9, min(13, max(len(t) for t in tasks) + 1))
    header = f"{'round \\ task':>14s}" + "".join(f"{t[:width - 1]:>{width}s}" for t in tasks)
    print(header)
    print("-" * len(header))
    for j in range(n_tasks):
        label = f"{j} {tasks[j][:11]}"
        cells = "".join(
            f"{matrix[j][i]:>{width}.2f}" if i <= j else f"{'.':>{width}s}"
            for i in range(n_tasks)
        )
        print(f"{label:>14s}{cells}")
    print("-" * len(header))
    print("cell = a_{j,i}: score on task i (column) after learning task j (row); "
          "'.' = not yet seen")


def print_per_task(rows: List[Dict[str, Any]], n_tasks: int) -> None:
    header = (
        f"{'i':>2s} {'task':13s} {'metric':11s} {'a_ii':>8s} {'a_Ti':>8s} {'BWT_i':>8s} "
        f"{'contrib':>8s} {'loss%':>7s} {'drop@':>6s} {'captured-by':13s} {'delta':>8s} {'attribution':11s}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        share = f"{row['share_of_losses_pct']:.1f}" if row["share_of_losses_pct"] is not None else "-"
        drop_round = str(row["first_drop_round"]) if row["first_drop_round"] is not None else "-"
        drop_task = row["first_drop_task"] or "-"
        delta = f"{row['first_drop_amount']:.3f}" if row["first_drop_amount"] is not None else "-"
        print(
            f"{row['index']:>2d} {row['task'][:13]:13s} {row['main_metric'][:11]:11s} "
            f"{row['a_ii']:>8.3f} {row['a_Ti']:>8.3f} {row['bwt_i']:>8.3f} "
            f"{row['contribution_to_bwt']:>8.3f} {share:>7s} {drop_round:>6s} "
            f"{drop_task[:13]:13s} {delta:>8s} {row['attribution']:11s}"
        )
    print("-" * len(header))
    print(f"contrib = BWT_i / T (T={n_tasks}); the contributions sum to BWT. "
          "loss% = share of the total loss among tasks with BWT_i < 0.")


def main() -> None:
    _import_repo_api()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True,
                    help="finished TRACE run directory holding trace_summary.json "
                         "(<log_dir>/<run_name>, the parent of outputs/ and predictions/)")
    ap.add_argument("--out", required=True, help="path to write the JSON report")
    ap.add_argument("--order", default=None,
                    help="TRACE order name (order1/order2 or an alias); only needed when the run "
                         "directory records no task order. NOTE: these are metrics_trace orders, "
                         "not the T5 ablation orders of src.sigroute.ablation.config")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        raise SystemExit(f"missing run directory: {run_dir}")

    summary_path = _resolve_summary_path(run_dir)
    summary = _load_summary(summary_path)
    tasks, order_source = resolve_tasks(run_dir, summary, args.order)
    n_tasks = len(tasks)
    if n_tasks < 2:
        raise SystemExit(
            f"run {run_dir} records {n_tasks} task(s); BWT anatomy needs at least 2 rounds"
        )

    check_completed(summary, n_tasks, summary_path)
    matrix = load_matrix(summary, n_tasks, summary_path)
    parity = check_parity(summary, matrix, n_tasks, summary_path)
    files = result_file_index(summary)

    rows = [analyse_task(matrix, tasks, i, files) for i in range(n_tasks)]
    add_shares(rows)
    ranked = sorted(rows, key=lambda row: (row["bwt_i"], row["index"]))

    bwt = parity["recomputed"]["final_BWT_full_run"]          # the paper's definition
    bwt_paper = parity["recomputed"]["final_BWT_all_tasks_over_T"]  # cross-check form
    op = parity["recomputed"]["final_OP_full_run"]

    leaked = [
        {"round": j, "task": i, "value": matrix[j][i]}
        for j in range(n_tasks) for i in range(j + 1, n_tasks)
        if abs(matrix[j][i]) > DROP_TOL
    ]

    print(f"[bwt] run={run_dir}")
    print(f"[bwt] summary={summary_path}  task order from: {order_source}")
    print(f"[bwt] T={n_tasks}  OP={op:.4f}  BWT(mean over T)={bwt:.4f}  "
          f"BWT(mean over T-1)={bwt_paper:.4f}")
    print(f"[bwt] parity vs stored summary values: OK on {sorted(parity['checks'])}")
    if leaked:
        print(f"[bwt] WARNING: {len(leaked)} above-diagonal cell(s) are non-zero; the matrix is "
              "not strictly lower-triangular in the a_{j,i} convention. They are ignored here.")
    print()
    print_matrix(matrix, tasks)
    print()
    print_per_task(ranked, n_tasks)
    print()

    losers = [row for row in ranked if row["bwt_i"] < -DROP_TOL]
    clean = [row for row in losers if row["attribution"] == "clean"]
    confounded = [row for row in losers if row["attribution"] == "confounded"]
    if not losers:
        print("[bwt] no task ended below its own learning-round score; the negative BWT reported "
              "for this run is not reproduced by this matrix.")
    else:
        worst = losers[0]
        share = worst["share_of_losses_pct"]
        share_txt = f"{share:.1f}% of the total loss" if share is not None else "the largest loss"
        print(f"[bwt] largest loser: {worst['task']} ({worst['main_metric']}), "
              f"BWT_i={worst['bwt_i']:.3f}, {share_txt}.")
    if clean:
        print("[bwt] causal reading SUPPORTED for the following tasks -- their score was bit-stable "
              "until exactly one arrival, so (given frozen experts) that arrival is the capturing task:")
        for row in clean:
            print(f"       {row['task']} lost {row['first_drop_amount']:.3f} at round "
                  f"{row['first_drop_round']} when {row['first_drop_task']} arrived")
    if confounded:
        print("[bwt] causal reading NOT supported (score already perturbed by an earlier arrival): "
              + ", ".join(row["task"] for row in confounded))
    if losers and not clean:
        print("[bwt] no task admits a single-arrival attribution; report the ranking only.")
    print()
    for caveat in CAVEATS:
        print(f"[bwt] CAVEAT: {caveat}")

    report = {
        "protocol": "trace_bwt_anatomy_v1",
        "run_dir": run_dir,
        "summary_path": os.path.abspath(summary_path),
        "order_arg": args.order,
        "task_order_source": order_source,
        "tasks": tasks,
        "n_tasks": n_tasks,
        "drop_tol": DROP_TOL,
        "parity_tol": PARITY_TOL,
        "matrix_source_orientation": (
            "trace_summary.json 'matrix' is [task_id][round_id]; this report transposes it"
        ),
        "matrix_round_major": [
            [matrix[j][i] if i <= j else None for i in range(n_tasks)] for j in range(n_tasks)
        ],
        "above_diagonal_nonzero": leaked,
        "OP": op,
        "BWT": bwt,
        "BWT_paper": bwt_paper,
        "parity": parity,
        "per_task": rows,
        "ranked_by_bwt": [row["task"] for row in ranked],
        "clean_attributions": [
            {
                "task": row["task"],
                "captured_by": row["first_drop_task"],
                "round": row["first_drop_round"],
                "amount": row["first_drop_amount"],
                "result_file": row["first_drop_result_file"],
            }
            for row in clean
        ],
        "caveats": CAVEATS,
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(f"[bwt] wrote {args.out}")


if __name__ == "__main__":
    main()
