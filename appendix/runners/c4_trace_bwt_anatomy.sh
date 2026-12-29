#!/usr/bin/env bash
# =============================================================================
# Appendix item C4 — TRACE backward-transfer anatomy: which task's arrival cost
# which earlier task (appendix section "TRACE backward-transfer anatomy").
#
# REVIEWER POINT ANSWERED
#   R4 con #7: SigRoute reports negative BWT on TRACE against Any-SSR's exact
#   0.00, and main section 4.2 disposes of it in one sentence with no number.
#
# WHY THE ANSWER IS FORCED BY THE ARCHITECTURE
#   Every expert LoRA is FROZEN the moment its round ends, and continual
#   evaluation re-decodes the SAME held-out test set at every later round. A
#   frozen expert applied to a fixed input produces a fixed generation, so task
#   i's score can only move between round i and round T if some example of task
#   i stopped being routed to expert i. The round at which a_{j,i} first departs
#   from a_{i,i} therefore names the arriving task whose signature captured
#   those inputs, and the per-task table turns one hand-wave into numbers.
#   WHAT THIS DOES NOT COVER — and the appendix paragraph must carry it:
#     * the frozen-expert premise is an ASSUMPTION of the causal reading; no
#       artifact in the run directory records that the bank was frozen;
#     * TRACE averages heterogeneous per-task metrics (accuracy, ROUGE-L, fuzzy
#       similarity, SARI) rescaled to 0-100, so per-task BWT_i values are NOT
#       commensurable — rank the culprits, do not add meaning to the units;
#     * a task perturbed by more than one arrival is reported as 'confounded'
#       and cannot be attributed to a single capturing task from this matrix.
#
# COST: 0-GPU. No model, no data, no forward pass, no re-scoring. It reads one
#   already-written JSON summary. Seconds.
#
# REQUIRED ARTIFACTS
#   analysis/trace_bwt_anatomy.py   — the analysis script, CLI frozen as
#       --run_dir DIR --out PATH [--order ORDER].
#   <run-dir>/trace_summary.json    — THE required artifact. It is written by
#       the TRACE scoring step of scripts/run_sepia_trace_llama_cl.sh (and of
#       scripts/run_sepia_trace_llama_eval.sh) as
#       "${LOG_DIR}/${RUN_NAME}/trace_summary.json", and its "matrix" key is the
#       persisted continual matrix. If a run has predictions/ but no summary,
#       regenerate it on the machine that has the scoring dependencies:
#           python entrypoints/run_sepia_trace_llama_cl.py --score_only \
#               --order <order> --prediction_dir <run-dir>/predictions \
#               --score_output <run-dir>/trace_summary.json
#       Do NOT expect this runner to re-score: the analysis script deliberately
#       does not touch predictions/results-*.json, because metrics_trace falls
#       back to hand-rolled metric implementations when rouge / fuzzywuzzy /
#       datasets are missing, and mixing those values into a matrix scored on
#       the GPU host is exactly the silent-fallback hazard the README warns of.
#   <run-dir>/predictions/          — OPTIONAL. Referenced only as the place to
#       inspect a drop by hand; nothing is read from it.
#   --order                         — OPTIONAL. Needed only when the run records
#       no task order (checked in this precedence: trace_summary.json:tasks,
#       trace_task_order.json, outputs/task_order.txt). If the run DOES record
#       one and --order disagrees, the analysis script aborts rather than
#       re-label the columns.
#
#   Nothing needed here exists on the machine this file was written on: the
#   TRACE run directory has to be copied from the GPU machine first (only
#   data/embeddings_t5/t5-large/Long_Sequence is local, and that is the T5
#   Long-Sequence pipeline, not TRACE). This runner checks before doing work.
#
# EXAMPLE
#   bash appendix/runners/c4_trace_bwt_anatomy.sh \
#       --run-dir /data/gpu/logs_and_outputs/sepia_trace_order1_llama --order order1
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${RUN_DIR:=}"
: "${ORDER:=}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/c4_trace_bwt_anatomy}"
: "${OUT:=}"

usage() {
    cat <<'EOF'
Usage: bash appendix/runners/c4_trace_bwt_anatomy.sh --run-dir DIR [options]

Required:
  --run-dir DIR    finished TRACE run: <...>/logs_and_outputs/<run_name>,
                   holding trace_summary.json (the parent of outputs/ and predictions/)

Options:
  --order ORDER    order1|order2 (aliases: trace, trace1, trace2, tracer1,
                   tracer2, canonical, standard). Pass it only when the run
                   directory records no task order; if it records one, --order
                   must agree with it or the analysis script aborts.
  --out-dir DIR    report directory (default: <repo>/outputs/appendix/c4_trace_bwt_anatomy)
  --out PATH       exact JSON report path; overrides --out-dir
  -h, --help       this message

Every option also reads an environment variable of the same name in upper snake
case (RUN_DIR, ORDER, OUT_DIR, OUT); the command line wins.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --order) ORDER="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

fail() { printf '[ERROR] %s\n' "$1" >&2; exit 2; }

need_dir() {
    [[ -d "$1" ]] || fail "missing directory: $1
        ($2)"
}

abspath() {
    if [[ -d "$1" ]]; then (cd "$1" && pwd); else printf '%s\n' "${1%/}"; fi
}

# ── preflight ────────────────────────────────────────────────────────────────
PY_SCRIPT="${REPO_ROOT}/analysis/trace_bwt_anatomy.py"
[[ -f "${PY_SCRIPT}" ]] || fail "missing analysis script: ${PY_SCRIPT}
        (appendix item C4 freezes its CLI as: --run_dir DIR --out PATH [--order ORDER])"

[[ -n "${RUN_DIR}" ]] || fail "--run-dir is required (a finished TRACE run directory)"
need_dir "${RUN_DIR}" "--run-dir: finished TRACE run, the parent of outputs/ and predictions/"
RUN_DIR="$(abspath "${RUN_DIR}")"
RUN_NAME="$(basename "${RUN_DIR}")"

if [[ -n "${ORDER}" ]]; then
    # names and aliases as defined in src/sigroute/evaluation/metrics_trace.py
    case "${ORDER}" in
        order1|order2|trace|trace1|trace2|tracer1|tracer2|canonical|standard) ;;
        *) fail "unknown TRACE --order: ${ORDER}
        (expected order1|order2, or an alias from src/sigroute/evaluation/metrics_trace.py:
         trace, trace1, trace2, tracer1, tracer2, canonical, standard.
         These are NOT the T5 ablation orders of src/sigroute/ablation/config.py)" ;;
    esac
fi

SUMMARY_PATH="${RUN_DIR}/trace_summary.json"
PRED_DIR="${RUN_DIR}/predictions"
if [[ ! -f "${SUMMARY_PATH}" ]]; then
    if [[ -d "${PRED_DIR}" ]]; then
        fail "missing TRACE summary: ${SUMMARY_PATH}
        (${PRED_DIR} exists, so re-score it where the scoring dependencies live:
         python entrypoints/run_sepia_trace_llama_cl.py --score_only \\
             --order <order> --prediction_dir ${PRED_DIR} \\
             --score_output ${SUMMARY_PATH})"
    fi
    fail "missing TRACE summary: ${SUMMARY_PATH}
        (${PRED_DIR} is absent as well: this is not a finished TRACE run directory)"
fi

# The oracle summary is a different experiment (each task evaluated only at its
# own round): no off-diagonal cells, so no BWT to anatomise. Say so if someone
# points this runner at a run that only has that file.
if [[ -f "${RUN_DIR}/trace_oracle_summary.json" ]]; then
    printf '[c4] NOTE: %s/trace_oracle_summary.json is present and is NOT used.\n' "${RUN_DIR}"
    printf '[c4]       It is the current-task-only oracle run; it has no off-diagonal cells.\n'
fi

if [[ -d "${PRED_DIR}" ]]; then
    N_RESULTS="$(find "${PRED_DIR}" -maxdepth 1 -type f -name 'results-*.json' | wc -l | tr -d ' ')"
    printf '[c4] predictions/ present (%s result files) — not read, only a place to inspect a drop.\n' "${N_RESULTS}"
else
    printf '[c4] predictions/ absent — fine: the anatomy is computed from trace_summary.json alone.\n'
fi

if [[ -z "${OUT}" ]]; then
    OUT="${OUT_DIR}/trace_bwt_anatomy_${RUN_NAME}.json"
fi
OUT_PARENT="$(dirname "${OUT}")"
mkdir -p "${OUT_PARENT}"

# KMP_DUPLICATE_LIB_OK is not optional on macOS (see README); harmless elsewhere.
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

CMD=("${PYTHON_BIN}" "${PY_SCRIPT}" --run_dir "${RUN_DIR}" --out "${OUT}")
if [[ -n "${ORDER}" ]]; then CMD+=(--order "${ORDER}"); fi

printf '[c4] run=%s summary=%s order=%s\n' "${RUN_NAME}" "${SUMMARY_PATH}" "${ORDER:-<from run dir>}"
printf '[c4] +'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"

printf '[c4] done. Report: %s\n' "${OUT}"
printf '[c4] Read it as attribution, not causation: experts are frozen, so a per-task drop can\n'
printf '[c4] only come from routing — but a coincident arrival is still only a coincidence, and\n'
printf '[c4] per-task BWT values are not commensurable across TRACE metrics.\n'
