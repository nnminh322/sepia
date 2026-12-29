#!/usr/bin/env bash
# =============================================================================
# Appendix item B1 — routing error as a function of the number of tasks t.
#
# Reviewer point answered: all four reviewers ask the same scalability question
#   ("what happens at T=50 / T=100?"). This is the honest answer that does not
#   extrapolate: the measured slope of routing error over t = 1..15, split into
#   old-to-new captures and new-to-old captures. It runs
#   analysis/routing_error_curve.py, which replays the held-out test embeddings
#   of tasks[0..r-1] through the round-r router checkpoint.
#
# COST: 0-GPU. Loads stored signatures and scores cached embeddings on CPU.
#   The expert bank is never touched, so the curve is a pure router property.
#
# WHY BOTH ORDERS ARE REQUIRED HERE, unlike every other routing-error table:
#   The final-bank error counts elsewhere in the paper are order-invariant. A
#   task signature is fit only from that task's own train split and is frozen on
#   arrival, so after the last round the bank is the same set of 15 signatures
#   whichever sequence produced it, and argmax over those 15 gives the same
#   decision per example. That invariance is a property of the ENDPOINT only.
#   This curve is measured on the PREFIX tasks[0..r-1]: at round r the router
#   knows a different subset of tasks under long_order3 than under long_order4,
#   so every interior point of the curve is order-dependent. The old-to-new /
#   new-to-old split is order-dependent at every round including the last,
#   because "old" and "new" are defined by arrival index. One order therefore
#   cannot stand in for the other, and reporting a single curve would silently
#   claim a generality the measurement does not have. Default: both long orders.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (checked by the preflight):
#   1. <run-dir>/outputs/<r>-<task_r>/saved_weights/tbdpen_stats.npz
#      for EVERY round r = 1..T. Per-round checkpoints, not just the final one.
#      These are produced on the GPU machine and must be copied over; nothing in
#      outputs/logs_and_outputs is tracked by git.
#   2. <emb-dir>/<task>/test.npz for every task.
#      On this machine data/embeddings_t5/t5-large/Long_Sequence holds train.npz
#      only, so the test split has to be copied from the GPU machine as well.
#   No pred_cache is needed: this item reports routing error, not AP.
#
# Usage examples:
#   bash appendix/runners/b1_routing_error_curve.sh
#   bash appendix/runners/b1_routing_error_curve.sh --order long_order4 \
#       --run-dir outputs/logs_and_outputs/sigroute_t5l_long_order4_s42
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${PREFIX:=sigroute}"
: "${SEED:=42}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b1}"
: "${SPLIT:=test}"

CURVE="${REPO_ROOT}/analysis/routing_error_curve.py"
EMB_DIR=""
ORDERS=()
RUN_DIRS=()

usage() {
    sed -n '2,43p' "$0"
    cat <<USAGE

Usage: bash appendix/runners/b1_routing_error_curve.sh [options]

  --order ORDER      repeatable; default runs long_order3 AND long_order4
  --run-dir DIR      repeatable; either omitted (derived per order as
                     outputs/logs_and_outputs/${PREFIX}_t5l_<bench>_<tag>_s${SEED})
                     or given exactly once per --order, in the same sequence
  --emb-dir DIR      <root>/<benchmark> with <task>/<split>.npz; default is
                     derived per order from ${EMB_ROOT}
  --out-dir DIR      report directory (default: ${OUT_DIR})
  --seed INT         only used to derive run names (default: ${SEED})
  --prefix STR       only used to derive run names (default: ${PREFIX})
  --python BIN       python interpreter (default: ${PYTHON_BIN})
  -h, --help         this text
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDERS+=("$2"); shift 2 ;;
        --run-dir) RUN_DIRS+=("$2"); shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --prefix) PREFIX="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage; exit 2 ;;
    esac
done

if [[ ${#ORDERS[@]} -eq 0 ]]; then
    ORDERS=(long_order3 long_order4)
fi
if [[ ${#RUN_DIRS[@]} -gt 0 && ${#RUN_DIRS[@]} -ne ${#ORDERS[@]} ]]; then
    printf '[ERROR] got %d --run-dir and %d --order.\n' "${#RUN_DIRS[@]}" "${#ORDERS[@]}" >&2
    printf '        This curve is order-dependent (see the header), so a run directory\n' >&2
    printf '        cannot be shared across orders. Pass one --run-dir per --order in the\n' >&2
    printf '        same sequence, or pass none and let the names be derived.\n' >&2
    exit 2
fi

if [[ ! -f "${CURVE}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${CURVE}" >&2
    exit 2
fi

benchmark_of() {
    case "$1" in
        long_order3) printf 'Long_Sequence long order3\n' ;;
        long_order4) printf 'Long_Sequence long order4\n' ;;
        superni_order1) printf 'SuperNI superni order1\n' ;;
        superni_order2) printf 'SuperNI superni order2\n' ;;
        *) return 1 ;;
    esac
}

# ── preflight: resolve and check every path before any scoring happens ───────
RESOLVED_RUNS=()
RESOLVED_EMBS=()
for idx in "${!ORDERS[@]}"; do
    order="${ORDERS[${idx}]}"
    if ! meta="$(benchmark_of "${order}")"; then
        printf '[ERROR] unknown --order %s (long_order3|long_order4|superni_order1|superni_order2)\n' \
            "${order}" >&2
        exit 2
    fi
    benchmark="$(printf '%s\n' "${meta}" | cut -d' ' -f1)"
    bench_tag="$(printf '%s\n' "${meta}" | cut -d' ' -f2)"
    order_tag="$(printf '%s\n' "${meta}" | cut -d' ' -f3)"

    if [[ ${#RUN_DIRS[@]} -gt 0 ]]; then
        run_dir="${RUN_DIRS[${idx}]}"
    else
        run_dir="${REPO_ROOT}/outputs/logs_and_outputs/${PREFIX}_t5l_${bench_tag}_${order_tag}_s${SEED}"
    fi
    if [[ -n "${EMB_DIR}" ]]; then
        emb_dir="${EMB_DIR}"
    else
        emb_dir="${EMB_ROOT}/${benchmark}"
    fi

    if [[ ! -d "${run_dir}" ]]; then
        printf '[ERROR] missing run directory for %s: %s\n' "${order}" "${run_dir}" >&2
        printf '        Copy the completed run (with its per-round saved_weights) from the\n' >&2
        printf '        GPU machine, or pass --run-dir explicitly.\n' >&2
        exit 2
    fi
    if [[ ! -d "${emb_dir}" ]]; then
        printf '[ERROR] missing embedding directory for %s: %s\n' "${order}" "${emb_dir}" >&2
        exit 2
    fi

    tasks=()
    while IFS= read -r task; do
        tasks+=("${task}")
    done < <("${PYTHON_BIN}" -c 'import sys; sys.path.insert(0, sys.argv[1]); from src.sigroute.ablation.config import ORDERS, normalize_order; print("\n".join(ORDERS[normalize_order(sys.argv[2])]))' "${REPO_ROOT}" "${order}")
    if [[ ${#tasks[@]} -eq 0 ]]; then
        printf '[ERROR] could not resolve the task list for %s\n' "${order}" >&2
        exit 2
    fi

    round=0
    for task in "${tasks[@]}"; do
        round=$((round + 1))
        stats="${run_dir}/outputs/${round}-${task}/saved_weights/tbdpen_stats.npz"
        if [[ ! -f "${stats}" ]]; then
            printf '[ERROR] missing round-%d router checkpoint: %s\n' "${round}" "${stats}" >&2
            printf '        The curve needs EVERY round, not only the final one.\n' >&2
            exit 2
        fi
        emb="${emb_dir}/${task}/${SPLIT}.npz"
        if [[ ! -f "${emb}" ]]; then
            printf '[ERROR] missing %s embedding: %s\n' "${SPLIT}" "${emb}" >&2
            exit 2
        fi
    done

    RESOLVED_RUNS+=("${run_dir}")
    RESOLVED_EMBS+=("${emb_dir}")
    printf '[b1] preflight OK: order=%s rounds=%d run=%s\n' "${order}" "${#tasks[@]}" "${run_dir}"
done

mkdir -p "${OUT_DIR}"

# sklearn k-means is reachable through the router load path; on macOS these two
# are not optional (see README section 2).
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

for idx in "${!ORDERS[@]}"; do
    order="${ORDERS[${idx}]}"
    out="${OUT_DIR}/routing_error_curve_${order}.json"
    printf '\n[b1] $ %s %s --run_dir %s --order %s --emb_dir %s --split %s --out %s\n' \
        "${PYTHON_BIN}" "${CURVE}" "${RESOLVED_RUNS[${idx}]}" "${order}" \
        "${RESOLVED_EMBS[${idx}]}" "${SPLIT}" "${out}"
    "${PYTHON_BIN}" "${CURVE}" \
        --run_dir "${RESOLVED_RUNS[${idx}]}" \
        --order "${order}" \
        --emb_dir "${RESOLVED_EMBS[${idx}]}" \
        --split "${SPLIT}" \
        --out "${out}"
done

printf '\n[b1] DONE. Reports under %s\n' "${OUT_DIR}"
printf '[b1] The appendix figure plots errors vs t for each order separately;\n'
printf '     do not average the two curves -- the interior points measure\n'
printf '     different task subsets.\n'
