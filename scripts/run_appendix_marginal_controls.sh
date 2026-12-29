#!/usr/bin/env bash
# Reproduce the two routing-only marginal controls used by the appendix:
#   1) Gaussian K=5 with the same SS-diagonal shrinkage as Statistical K=5;
#   2) Student-t K=5 with shrinkage disabled.
#
# The controls reuse the same frozen T5 embeddings, K-means seed, component
# budget, and score-only routing path. They do not train or evaluate a LoRA
# expert bank. Each command prints a machine-readable JSON record containing
# routing accuracy, error count, total examples, and provenance.
#
# Kaggle example:
#   MODEL=/kaggle/input/datasets/natmin322/t5-large \
#   ORDER=long_order4 \
#   bash scripts/run_appendix_marginal_controls.sh
#
# Validate commands without executing the controls:
#   DRY_RUN=1 bash scripts/run_appendix_marginal_controls.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL="${MODEL:-/kaggle/input/datasets/natmin322/t5-large}"
# Refactor leftover: benchmark moved to <root>/data/CL_Benchmark.
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/CL_Benchmark}"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/t5_sepia_defaults.env}"
ORDER="${ORDER:-long_order4}"
GPU_IDS="${GPU_IDS:-0}"
SEED="${SEED:-42}"
PREFIX="${PREFIX:-sigroute_appendix_marginals}"
# Refactor leftover: results moved to <root>/outputs/results.
RESULT_DIR="${RESULT_DIR:-${REPO_ROOT}/outputs/results/appendix_marginal_controls}"
DRY_RUN="${DRY_RUN:-0}"

case "${ORDER}" in
    long_order3|long_order4) ;;
    *)
        echo "[ERROR] ORDER must be long_order3 or long_order4, got: ${ORDER}" >&2
        exit 2
        ;;
esac

for required in \
    "${REPO_ROOT}/entrypoints/run_t5_ablation_study.py" \
    "${CONFIG}" \
    "${DATA_DIR}/Long_Sequence"; do
    if [[ ! -e "${required}" ]]; then
        echo "[ERROR] Missing required path: ${required}" >&2
        exit 2
    fi
done

mkdir -p "${RESULT_DIR}"

COMMON_ARGS=(
    --order "${ORDER}"
    --stage prepare
    --prefix "${PREFIX}"
    --model "${MODEL}"
    --config "${CONFIG}"
    --data-dir "${DATA_DIR}"
    --gpu-ids "${GPU_IDS}"
    --seed "${SEED}"
    --residual-max-samples 500
)
if [[ "${DRY_RUN}" == "1" ]]; then
    COMMON_ARGS+=(--dry-run)
fi

run_control() {
    local variant="$1"
    local log_path="${RESULT_DIR}/${ORDER}_${variant}_s${SEED}.log"
    echo "[CONTROL] variant=${variant} order=${ORDER} seed=${SEED}"
    "${PYTHON_BIN}" "${REPO_ROOT}/entrypoints/run_t5_ablation_study.py" \
        "${COMMON_ARGS[@]}" \
        --ablation "${variant}" \
        2>&1 | tee "${log_path}"
    echo "[CONTROL] log=${log_path}"
}

run_control gaussian_k5
run_control student_k5_no_shrinkage

echo "[DONE] Both appendix marginal controls completed."
echo "[DONE] Copy only the final [ablation-router-ready] JSON record from each log."
