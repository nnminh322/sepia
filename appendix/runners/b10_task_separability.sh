#!/usr/bin/env bash
# =============================================================================
# Appendix item B10 -- is the frozen representation separable, and is the score
#                      calibrated across arrival positions?
#
# Reviewer point : #2 ("is a frozen backbone adequate?", and question 2: "how
#                  sensitive is the method to the calibration of these scores,
#                  especially given that they are estimated sequentially on
#                  different data distributions?"), #3 (asked for inter- versus
#                  intra-task separation diagnostics), #4 (frozen-space adequacy,
#                  and suggested visualising the signatures).
#                  All three land on one unmeasured premise.  The method assumes
#                  a frozen encoder already separates the tasks; the paper shows
#                  only the end-to-end routing accuracy, which conflates that
#                  premise with the scoring rule.  This item measures the premise
#                  directly -- pairwise signature overlap plus the distribution
#                  of S_u on task u's own data against every other task's -- and
#                  it turns the qualitative "two regimes" claim of the main paper
#                  (SuperNI separates cleanly, Long Sequence overlaps) into a
#                  number.  The calibration half is the direct answer to #2:
#                  if the score does not drift systematically with arrival index,
#                  sequential estimation on different distributions is not
#                  biasing the comparison.
#
# Cost           : 0-GPU / T1.  The cheapest item in the whole appendix plan on a
#                  per-reviewer-point basis: no generation, no pred_cache, no
#                  expert bank, no GPU -- one scoring pass over stored embeddings.
#
# Required artifacts (checked by the preflight, BEFORE any work):
#   1. analysis/task_separability.py, invoked through its frozen CLI contract
#      (--router_dir --emb_dir --order --split --out).
#   2. The final router checkpoint per order: <router-dir>/tbdpen_stats.npz.
#   3. Embeddings: <emb-dir>/<task>/<split>.npz for every task of each order.
#
#   WHAT IS ACTUALLY ON THIS MACHINE, precisely -- the plan's claim that "half of
#   B10 runs with nothing copied" is true only with a caveat worth stating once:
#   data/embeddings_t5/t5-large/Long_Sequence holds all 15 tasks but ONLY
#   train.npz; there is no test.npz anywhere in this tree, and the loader refuses
#   to substitute one split for another (a train fallback would turn a held-out
#   diagnostic into an in-sample one while keeping the "test" label).  So:
#     --split train  ->  embeddings are already here; only the router checkpoint
#                        has to be copied from the GPU machine;
#     --split test   ->  (the default, and the one to report) additionally needs
#                        the test.npz cache copied over.
#   The SuperNI embeddings are not in this tree at all.
#
# Writes         : <out-dir>/task_separability_<order>_<split>.json
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT
cd "${REPO_ROOT}"

: "${PYTHON_BIN:=python}"
: "${SPLIT:=test}"
: "${RUN_ROOT:=${REPO_ROOT}/outputs/logs_and_outputs}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${ROUTER_DIR:=}"
: "${EMB_DIR:=}"
: "${OUT_DIR:=}"

ORDERS_REQ=()

usage() {
    cat <<'USAGE'
Usage: bash appendix/runners/b10_task_separability.sh [options]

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
  --split SPLIT      test (default) | train
  --out-dir DIR      default: outputs/appendix/b10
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

: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b10}"

case "${SPLIT}" in
    train|test) ;;
    *) printf '[ERROR] --split must be train or test, got: %s\n' "${SPLIT}" >&2; exit 2 ;;
esac

if [[ ${#ORDERS_REQ[@]} -eq 0 ]]; then
    ORDERS_REQ=(long_order3 long_order4)
    printf '[b10] no --order given; running both long orders: %s\n' "${ORDERS_REQ[*]}"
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

SEPARABILITY_PY="${REPO_ROOT}/analysis/task_separability.py"
if [[ ! -f "${SEPARABILITY_PY}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${SEPARABILITY_PY}" >&2
    printf '[ERROR] This runner is written against the frozen CLI contract\n' >&2
    printf '[ERROR]   --router_dir DIR --emb_dir DIR --order ORDER --split {train,test} --out PATH\n' >&2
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
            printf '[ERROR] The loader never falls back to another split on purpose.  On this\n' >&2
            printf '[ERROR] machine only train.npz exists for Long_Sequence; pass --split train\n' >&2
            printf '[ERROR] for the in-sample variant, or copy the %s cache from the GPU machine.\n' "${SPLIT}" >&2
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

printf '[b10] split=%s  orders=%s\n' "${SPLIT}" "${ORDER_NAMES[*]}"
printf '[b10] out_dir=%s\n' "${OUT_DIR}"
if [[ "${SPLIT}" == "train" ]]; then
    printf '[b10] NOTE: --split train scores the signatures on the data they were fit on.\n'
    printf '[b10] That is an in-sample diagnostic: report it as such, never as held-out.\n'
fi

for i in "${!ORDER_NAMES[@]}"; do
    order="${ORDER_NAMES[${i}]}"
    router_dir="${ORDER_ROUTERS[${i}]}"
    emb_dir="${ORDER_EMBS[${i}]}"
    out_json="${OUT_DIR}/task_separability_${order}_${SPLIT}.json"
    printf '\n[b10] ---- order: %s ----\n' "${order}"
    run_py "${PYTHON_BIN}" "${SEPARABILITY_PY}" \
        --router_dir "${router_dir}" \
        --emb_dir "${emb_dir}" \
        --order "${order}" \
        --split "${SPLIT}" \
        --out "${out_json}"
    printf '[b10] wrote %s\n' "${out_json}"
done

printf '\n[b10] done: %d order(s) under %s\n' "${#ORDER_NAMES[@]}" "${OUT_DIR}"
