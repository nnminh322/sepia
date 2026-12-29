#!/usr/bin/env bash
# =============================================================================
# Appendix item B4 — sensitivity to the component budget K.
#
# Reviewer point answered: #1 asks explicitly whether K=5 is a tuned value. For
#   each K the runner rebuilds the whole causal router ladder with preset
#   statistical_k<K> (src/sigroute/ablation/router_build.py) and then predicts AP
#   over the FROZEN expert bank (src/sigroute/ablation/predict_ap.py). Only the
#   router changes; the expert bank, the embeddings and the generations are the
#   same objects in every row, so the resulting curve isolates K.
#
# COST: 0-GPU, but not free: each K refits 15 causal-prefix routers (k-means +
#   shrunken marginals over the complete train cache) on CPU. Budget minutes per
#   K, and expect K=10 to be the slowest.
#
# TWO FLAG SPELLINGS, ON PURPOSE. router_build.py takes kebab-case
#   (--variant/--embedding-dir/--run-dir) and predict_ap.py takes snake_case
#   (--run_dir/--router_dir/--emb_dir/--metric). That inconsistency is real and
#   documented in scripts/README.md ("the scripts grew at different times and did
#   not converge on one spelling"); the flag names are part of the run contract
#   that existing checkpoints resume against, so they are documented rather than
#   renamed. Do not "fix" one of them here.
#
# PRESETS: statistical_k1 and statistical_k5 already exist in
#   src/sigroute/ablation/config.py. statistical_k3 and statistical_k10 are being
#   added by a parallel change to that file. The preflight below queries
#   ROUTER_PRESETS and fails with the missing names before building anything, so
#   a missing preset costs a second rather than three routers' worth of CPU.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (checked by the preflight):
#   1. <embedding-dir>/<task>/train.npz — the signatures are fit from the
#      complete train cache. Present on this machine for Long_Sequence.
#   2. <embedding-dir>/<task>/test.npz — needed to route the held-out examples.
#      NOT present on this machine; copy it from the GPU machine.
#   3. <run-dir>/outputs/pred_cache/<task>/expert_<idx>.jsonl plus the run's
#      final-round predictions: AP is a pure lookup over that frozen cache.
#      Examples routed to a (task, expert) pair that was never cached are
#      reported by predict_ap.py as an explicit GPU top-up list -- read that
#      list before quoting any AP produced here.
#
# Usage examples:
#   bash appendix/runners/b4_k_sweep.sh
#   bash appendix/runners/b4_k_sweep.sh --order long_order3 --ks 1,5 --metric em
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${KS:=1,3,5,10}"
: "${PREFIX:=sigroute}"
: "${SEED:=42}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b4}"
: "${METRIC:=em}"
: "${RESIDUAL_MAX_SAMPLES:=500}"
: "${OVERWRITE:=0}"

BUILDER="${REPO_ROOT}/src/sigroute/ablation/router_build.py"
PREDICTOR="${REPO_ROOT}/src/sigroute/ablation/predict_ap.py"
EMBEDDING_DIR=""
RUN_DIR=""

usage() {
    sed -n '2,44p' "$0"
    cat <<USAGE

Usage: bash appendix/runners/b4_k_sweep.sh [options]

  --order ORDER          default: ${ORDER}
  --ks CSV               component budgets to sweep (default: ${KS})
  --embedding-dir DIR    <root>/<benchmark> with <task>/{train,test}.npz;
                         default derived from ${EMB_ROOT}
                         (kebab-case, matching router_build.py)
  --run-dir DIR          completed run holding outputs/pred_cache; default
                         outputs/logs_and_outputs/${PREFIX}_t5l_<bench>_<tag>_s${SEED}
  --out-dir DIR          routers and reports land here (default: ${OUT_DIR})
  --metric em|rougeL     per-example scorer for AP (default: ${METRIC})
  --seed INT             router build seed, also used to derive run names
                         (default: ${SEED})
  --prefix STR           only used to derive the run name (default: ${PREFIX})
  --overwrite            pass --overwrite to router_build.py (rebuild in place)
  --python BIN           python interpreter (default: ${PYTHON_BIN})
  -h, --help             this text
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDER="$2"; shift 2 ;;
        --ks) KS="$2"; shift 2 ;;
        --embedding-dir) EMBEDDING_DIR="$2"; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --metric) METRIC="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --prefix) PREFIX="$2"; shift 2 ;;
        --overwrite) OVERWRITE=1; shift ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage; exit 2 ;;
    esac
done

case "${ORDER}" in
    long_order3) BENCHMARK="Long_Sequence"; BENCH_TAG="long"; ORDER_TAG="order3" ;;
    long_order4) BENCHMARK="Long_Sequence"; BENCH_TAG="long"; ORDER_TAG="order4" ;;
    superni_order1) BENCHMARK="SuperNI"; BENCH_TAG="superni"; ORDER_TAG="order1" ;;
    superni_order2) BENCHMARK="SuperNI"; BENCH_TAG="superni"; ORDER_TAG="order2" ;;
    *)
        printf '[ERROR] unknown --order %s (long_order3|long_order4|superni_order1|superni_order2)\n' \
            "${ORDER}" >&2
        exit 2
        ;;
esac
case "${METRIC}" in
    em|rougeL) ;;
    *) printf '[ERROR] --metric must be em or rougeL, got %s\n' "${METRIC}" >&2; exit 2 ;;
esac

if [[ -z "${EMBEDDING_DIR}" ]]; then
    EMBEDDING_DIR="${EMB_ROOT}/${BENCHMARK}"
fi
if [[ -z "${RUN_DIR}" ]]; then
    RUN_DIR="${REPO_ROOT}/outputs/logs_and_outputs/${PREFIX}_t5l_${BENCH_TAG}_${ORDER_TAG}_s${SEED}"
fi

K_LIST=()
while IFS= read -r value; do
    K_LIST+=("${value}")
done < <(printf '%s\n' "${KS}" | tr ',' '\n' | tr -d ' ' | grep -v '^$' || true)
if [[ ${#K_LIST[@]} -eq 0 ]]; then
    printf '[ERROR] --ks parsed to an empty list (got %s)\n' "${KS}" >&2
    exit 2
fi
for k in "${K_LIST[@]}"; do
    case "${k}" in
        ''|*[!0-9]*)
            printf '[ERROR] --ks must be a comma-separated list of positive integers; got %s\n' "${k}" >&2
            exit 2
            ;;
    esac
done

# ── preflight: scripts, presets, embeddings, generation cache ────────────────
for required in "${BUILDER}" "${PREDICTOR}"; do
    if [[ ! -f "${required}" ]]; then
        printf '[ERROR] missing script: %s\n' "${required}" >&2
        exit 2
    fi
done
# The preset check comes first: it is the cheapest, and a missing
# statistical_k3 / statistical_k10 is the most likely reason this item cannot
# run yet.
AVAILABLE_PRESETS="$("${PYTHON_BIN}" -c 'import sys; sys.path.insert(0, sys.argv[1]); from src.sigroute.ablation.config import ROUTER_PRESETS; print(" ".join(sorted(ROUTER_PRESETS)))' "${REPO_ROOT}")"
MISSING_PRESETS=""
for k in "${K_LIST[@]}"; do
    preset="statistical_k${k}"
    case " ${AVAILABLE_PRESETS} " in
        *" ${preset} "*) ;;
        *) MISSING_PRESETS="${MISSING_PRESETS} ${preset}" ;;
    esac
done
if [[ -n "${MISSING_PRESETS}" ]]; then
    printf '[ERROR] missing router preset(s):%s\n' "${MISSING_PRESETS}" >&2
    printf '        They must exist in src/sigroute/ablation/config.py ROUTER_PRESETS.\n' >&2
    printf '        statistical_k3 and statistical_k10 arrive with a parallel change to this\n' >&2
    printf '        branch; fetch it, or restrict --ks to the presets that exist:\n' >&2
    printf '          %s\n' "${AVAILABLE_PRESETS}" >&2
    exit 2
fi

if [[ ! -d "${EMBEDDING_DIR}" ]]; then
    printf '[ERROR] missing embedding directory: %s\n' "${EMBEDDING_DIR}" >&2
    exit 2
fi
if [[ ! -d "${RUN_DIR}/outputs/pred_cache" ]]; then
    printf '[ERROR] missing generation cache: %s\n' "${RUN_DIR}/outputs/pred_cache" >&2
    printf '        predict_ap.py reads the frozen generations from there; without them\n' >&2
    printf '        there is no AP to report. Copy the run from the GPU machine.\n' >&2
    exit 2
fi

TASKS=()
while IFS= read -r task; do
    TASKS+=("${task}")
done < <("${PYTHON_BIN}" -c 'import sys; sys.path.insert(0, sys.argv[1]); from src.sigroute.ablation.config import ORDERS, normalize_order; print("\n".join(ORDERS[normalize_order(sys.argv[2])]))' "${REPO_ROOT}" "${ORDER}")
if [[ ${#TASKS[@]} -eq 0 ]]; then
    printf '[ERROR] could not resolve the task list for %s\n' "${ORDER}" >&2
    exit 2
fi
for task in "${TASKS[@]}"; do
    for split in train test; do
        emb="${EMBEDDING_DIR}/${task}/${split}.npz"
        if [[ ! -f "${emb}" ]]; then
            printf '[ERROR] missing %s embedding: %s\n' "${split}" "${emb}" >&2
            printf '        train.npz fits the signatures, test.npz routes the held-out examples.\n' >&2
            exit 2
        fi
    done
done
N_TASKS=${#TASKS[@]}
LAST_TASK="${TASKS[$((N_TASKS - 1))]}"
printf '[b4] preflight OK: order=%s tasks=%d ks=%s metric=%s\n' \
    "${ORDER}" "${N_TASKS}" "${KS}" "${METRIC}"

mkdir -p "${OUT_DIR}"

# router_build.py partitions each task with sklearn k-means; on macOS these two
# are not optional (see README section 2).
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

for k in "${K_LIST[@]}"; do
    variant="statistical_k${k}"
    router_run="${OUT_DIR}/router_${variant}_t5l_${BENCH_TAG}_${ORDER_TAG}_s${SEED}"
    router_dir="${router_run}/outputs/${N_TASKS}-${LAST_TASK}/saved_weights"
    report="${OUT_DIR}/predict_ap_${variant}_${ORDER}_${METRIC}.json"

    BUILD_ARGS=(
        --order "${ORDER}"
        --variant "${variant}"
        --embedding-dir "${EMBEDDING_DIR}"
        --run-dir "${router_run}"
        --seed "${SEED}"
        --signature-max-samples 0
        --residual-max-samples "${RESIDUAL_MAX_SAMPLES}"
        --device cpu
    )
    if [[ "${OVERWRITE}" == "1" ]]; then
        BUILD_ARGS+=(--overwrite)
    fi
    printf '\n[b4] === K=%s ===\n' "${k}"
    printf '[b4] $ %s %s %s\n' "${PYTHON_BIN}" "${BUILDER}" "${BUILD_ARGS[*]}"
    "${PYTHON_BIN}" "${BUILDER}" "${BUILD_ARGS[@]}"

    if [[ ! -f "${router_dir}/tbdpen_stats.npz" ]]; then
        printf '[ERROR] router build produced no final checkpoint: %s\n' \
            "${router_dir}/tbdpen_stats.npz" >&2
        exit 2
    fi

    printf '[b4] $ %s %s --run_dir %s --order %s --router_dir %s --emb_dir %s --metric %s --out %s\n' \
        "${PYTHON_BIN}" "${PREDICTOR}" "${RUN_DIR}" "${ORDER}" "${router_dir}" \
        "${EMBEDDING_DIR}" "${METRIC}" "${report}"
    "${PYTHON_BIN}" "${PREDICTOR}" \
        --run_dir "${RUN_DIR}" \
        --order "${ORDER}" \
        --router_dir "${router_dir}" \
        --emb_dir "${EMBEDDING_DIR}" \
        --metric "${METRIC}" \
        --out "${report}"
    printf '[b4] K=%s report: %s\n' "${k}" "${report}"
done

printf '\n[b4] DONE. Reports under %s\n' "${OUT_DIR}"
printf '[b4] The appendix table is one row per K (routing errors, predicted AP).\n'
printf '[b4] Check the uncovered-lookup count in each report before quoting an AP:\n'
printf '     a K that routes examples to a (task, expert) pair the cache never saw\n'
printf '     gives a BOUND, not a measurement.\n'
