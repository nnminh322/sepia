#!/usr/bin/env bash
# =============================================================================
# Appendix item B9 -- do the rank-0 and rank-r scores pick the same competitor?
#
# Reviewer point : #4, question 4, verbatim: "The training objective uses
#                  rank-zero scores exclusively, while routing uses rank-r
#                  corrected scores.  Could the authors comment on whether using
#                  corrected scores for training weighting would change results?
#                  If the rank-zero approximation suffices for identifying
#                  competitive regions, this is a strength worth highlighting;
#                  if not, it suggests the training signal could be further
#                  improved."
#                  That question has exactly two possible answers and the paper
#                  gives neither.  This item answers it with a measurement and
#                  WITHOUT retraining anything: on the train embeddings of each
#                  task, score every example under the rank-0 factorized score
#                  S_u ("anchor_logits") and under the rank-r corrected score
#                  S^(r)_u ("final_logits") from the SAME router checkpoint, and
#                  report how often the selected competitor u* changes and how
#                  the competition coefficient c correlates between the two.
#                  High agreement => using the cheap score for training is a
#                  design economy, not a compromise, and can be said so in one
#                  sentence.  Low agreement => say that too; it is a limitation
#                  with a named fix, which is a better position than silence.
#
#                  The split is TRAIN on purpose: the training objective saw the
#                  train distribution, so the agreement that matters is the one
#                  on the data the weighting was actually computed over.  A test
#                  split answers a different, less relevant question.
#
# Cost           : 0-GPU / T1, and the cheapest T1 dependency in the plan --
#                  route_debug over stored embeddings, one forward-free pass per
#                  task.  No generation, no pred_cache, no expert bank.
#
# Required artifacts (checked by the preflight, BEFORE any work):
#   1. analysis/gate_signal_agreement.py, invoked through its frozen CLI contract
#      (--router_dir --emb_dir --order --split --out).  That script is authored
#      separately from this runner, so the preflight names it explicitly rather
#      than letting python report an ordinary file-not-found three lines in.
#   2. The final router checkpoint per order: <router-dir>/tbdpen_stats.npz.
#      Copy from the GPU machine -- outputs/ in this tree has no checkpoint.
#   3. Train embeddings: <emb-dir>/<task>/train.npz for every task of each order.
#      Current machine: data/embeddings_t5/t5-large/Long_Sequence HAS all 15
#      train.npz files, so the router checkpoint is the ONLY missing input for
#      the two long orders.
#
# Both long orders are run by default.  The final signature bank is the same set
# of per-task signatures regardless of arrival order, but the ROUTER CHECKPOINT
# is per-run: its stored signature order is the arrival order, and load_router
# aborts when that order does not equal the requested task list.  One --router-dir
# therefore cannot serve two orders; use the {order} placeholder.
#
# Writes         : <out-dir>/gate_signal_agreement_<order>_<split>.json
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT
cd "${REPO_ROOT}"

: "${PYTHON_BIN:=python}"
: "${SPLIT:=train}"
: "${RUN_ROOT:=${REPO_ROOT}/outputs/logs_and_outputs}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${ROUTER_DIR:=}"
: "${EMB_DIR:=}"
: "${OUT_DIR:=}"

ORDERS_REQ=()

usage() {
    cat <<'USAGE'
Usage: bash appendix/runners/b9_gate_signal_agreement.sh [options]

  --router-dir DIR   final router checkpoint holding tbdpen_stats.npz.  Use a
                     literal {order} placeholder to serve several orders, e.g.
                       --router-dir outputs/logs_and_outputs/sigroute_t5l_{order}_s42/...
                     A plain path is allowed only with a single --order.
                     (default: outputs/logs_and_outputs/sigroute_t5l_<order>_s42/
                               outputs/<T>-<last task>/saved_weights)
  --emb-dir DIR      <root>/<benchmark> holding <task>/<split>.npz
                     (default: data/embeddings_t5/t5-large/<benchmark of the order>;
                      an explicit value cannot serve orders of both benchmarks)
  --order ORDER      repeatable (default: long_order3 and long_order4)
  --split SPLIT      train (default) | test
  --out-dir DIR      default: outputs/appendix/b9
  --help             this message
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --router-dir) ROUTER_DIR="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --order) ORDERS_REQ+=("$2"); shift 2 ;;
        --split) SPLIT="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b9}"

case "${SPLIT}" in
    train|test) ;;
    *) printf '[ERROR] --split must be train or test, got: %s\n' "${SPLIT}" >&2; exit 2 ;;
esac

if [[ ${#ORDERS_REQ[@]} -eq 0 ]]; then
    ORDERS_REQ=(long_order3 long_order4)
    printf '[b9] no --order given; running both long orders: %s\n' "${ORDERS_REQ[*]}"
fi

resolve_order() {
    "${PYTHON_BIN}" - "$1" <<'PY'
import os
import sys

sys.path.insert(0, os.environ["REPO_ROOT"])
from src.sigroute.ablation.config import ORDERS, normalize_order

try:
    name = normalize_order(sys.argv[1])
except ValueError as exc:
    raise SystemExit(f"[ERROR] {exc}")
print(name)
print(" ".join(ORDERS[name]))
PY
}

GATE_PY="${REPO_ROOT}/analysis/gate_signal_agreement.py"
if [[ ! -f "${GATE_PY}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${GATE_PY}" >&2
    printf '[ERROR] This runner is written against the frozen CLI contract\n' >&2
    printf '[ERROR]   --router_dir DIR --emb_dir DIR --order ORDER --split {train,test} --out PATH\n' >&2
    printf '[ERROR] and that script is authored separately.  Add it before running B9.\n' >&2
    exit 2
fi

if [[ -n "${ROUTER_DIR}" && "${ROUTER_DIR}" != *"{order}"* && ${#ORDERS_REQ[@]} -gt 1 ]]; then
    printf '[ERROR] --router-dir has no {order} placeholder but %d orders were requested.\n' \
        "${#ORDERS_REQ[@]}" >&2
    printf '[ERROR] A checkpoint stores its signatures in arrival order and load_router\n' >&2
    printf '[ERROR] aborts on a mismatch, so one checkpoint cannot serve two orders.\n' >&2
    exit 2
fi

# ---- phase 1: resolve every order and settle argument-level conflicts -------
ORDER_NAMES=()
ORDER_TASKS=()
ORDER_ROUTERS=()
ORDER_EMBS=()
SEEN_BENCHMARKS=""
for requested in "${ORDERS_REQ[@]}"; do
    if ! order_info="$(resolve_order "${requested}")"; then
        printf '[ERROR] --order %s is not a known order (see src/sigroute/ablation/config.py ORDERS)\n' \
            "${requested}" >&2
        exit 2
    fi
    order="${order_info%%$'\n'*}"
    tasks_str="${order_info#*$'\n'}"
    read -r -a tasks <<< "${tasks_str}"
    n_tasks=${#tasks[@]}
    last_task="${tasks[$((n_tasks - 1))]}"

    case "${order}" in
        long_order*) benchmark="Long_Sequence" ;;
        superni_order*) benchmark="SuperNI" ;;
        *) printf '[ERROR] cannot map order %s to a benchmark directory\n' "${order}" >&2; exit 2 ;;
    esac
    case " ${SEEN_BENCHMARKS} " in
        *" ${benchmark} "*) ;;
        *) SEEN_BENCHMARKS="${SEEN_BENCHMARKS} ${benchmark}" ;;
    esac

    if [[ -n "${ROUTER_DIR}" ]]; then
        router_dir="${ROUTER_DIR//\{order\}/${order}}"
    else
        router_dir="${RUN_ROOT}/sigroute_t5l_${order}_s42/outputs/${n_tasks}-${last_task}/saved_weights"
    fi
    if [[ -n "${EMB_DIR}" ]]; then
        emb_dir="${EMB_DIR}"
    else
        emb_dir="${EMB_ROOT}/${benchmark}"
    fi

    ORDER_NAMES+=("${order}")
    ORDER_TASKS+=("${tasks_str}")
    ORDER_ROUTERS+=("${router_dir}")
    ORDER_EMBS+=("${emb_dir}")
done

if [[ -n "${EMB_DIR}" ]]; then
    n_benchmarks="$(printf '%s' "${SEEN_BENCHMARKS}" | wc -w | tr -d ' ')"
    if [[ "${n_benchmarks}" -gt 1 ]]; then
        printf '[ERROR] an explicit --emb-dir cannot serve orders from two benchmarks (%s)\n' \
            "${SEEN_BENCHMARKS# }" >&2
        exit 2
    fi
fi

# ---- phase 2: every required path must exist before any python runs ---------
for i in "${!ORDER_NAMES[@]}"; do
    order="${ORDER_NAMES[${i}]}"
    router_dir="${ORDER_ROUTERS[${i}]}"
    emb_dir="${ORDER_EMBS[${i}]}"
    read -r -a tasks <<< "${ORDER_TASKS[${i}]}"

    if [[ ! -f "${router_dir}/tbdpen_stats.npz" ]]; then
        printf '[ERROR] missing router checkpoint for %s: %s/tbdpen_stats.npz\n' \
            "${order}" "${router_dir}" >&2
        printf '[ERROR] TBDPENRouter.load silently no-ops on a missing directory, so this\n' >&2
        printf '[ERROR] check exists to keep an empty router from being reported as a result.\n' >&2
        exit 2
    fi
    if [[ ! -d "${emb_dir}" ]]; then
        printf '[ERROR] missing embedding directory for %s: %s\n' "${order}" "${emb_dir}" >&2
        exit 2
    fi
    for task in "${tasks[@]}"; do
        if [[ ! -f "${emb_dir}/${task}/${SPLIT}.npz" ]]; then
            printf '[ERROR] missing embeddings: %s\n' "${emb_dir}/${task}/${SPLIT}.npz" >&2
            printf '[ERROR] The loader never falls back to another split on purpose.\n' >&2
            exit 2
        fi
    done
done

mkdir -p "${OUT_DIR}"

run_py() {
    printf '[cmd] OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

printf '[b9] split=%s  orders=%s\n' "${SPLIT}" "${ORDER_NAMES[*]}"
printf '[b9] out_dir=%s\n' "${OUT_DIR}"

for i in "${!ORDER_NAMES[@]}"; do
    order="${ORDER_NAMES[${i}]}"
    router_dir="${ORDER_ROUTERS[${i}]}"
    emb_dir="${ORDER_EMBS[${i}]}"
    out_json="${OUT_DIR}/gate_signal_agreement_${order}_${SPLIT}.json"
    printf '\n[b9] ---- order: %s ----\n' "${order}"
    run_py "${PYTHON_BIN}" "${GATE_PY}" \
        --router_dir "${router_dir}" \
        --emb_dir "${emb_dir}" \
        --order "${order}" \
        --split "${SPLIT}" \
        --out "${out_json}"
    printf '[b9] wrote %s\n' "${out_json}"
done

printf '\n[b9] done: %d order(s) under %s\n' "${#ORDER_NAMES[@]}" "${OUT_DIR}"
