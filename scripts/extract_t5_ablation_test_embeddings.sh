#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL=""
ARTIFACT_DIR="${ARTIFACT_DIR:-${REPO_ROOT}/ablation_t5_large}"
# Refactor leftover: the benchmark moved to <root>/data/CL_Benchmark, so this
# default pointed at a path that no longer exists.
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/CL_Benchmark}"
DEVICE="cuda"
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
        --data-root) DATA_ROOT="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        -h|--help)
            printf 'Usage: bash %s --model /path/to/t5-large [--artifact-dir DIR] [--device cuda]\n' "$0"
            exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

[[ -n "${MODEL}" ]] || { printf '[ERROR] --model is required\n' >&2; exit 2; }
[[ -d "${DATA_ROOT}/SuperNI" ]] || { printf '[ERROR] missing %s/SuperNI\n' "${DATA_ROOT}" >&2; exit 1; }

"${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/embeddings/extract_t5.py" \
    --model "${MODEL}" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${ARTIFACT_DIR}/embeddings_t5" \
    --benchmarks SuperNI \
    --max_length 512 \
    --batch_size 64 \
    --splits test \
    --device "${DEVICE}"

MODEL_NAME="$(basename "${MODEL%/}")"
TEST_DIR="${ARTIFACT_DIR}/embeddings_t5/${MODEL_NAME}/SuperNI"
N_TEST="$(find "${TEST_DIR}" -type f -name test.npz | wc -l | tr -d ' ')"
[[ "${N_TEST}" -eq 15 ]] || { printf '[ERROR] expected 15 test.npz, found %s under %s\n' "${N_TEST}" "${TEST_DIR}" >&2; exit 1; }
printf '[OK] 15 test.npz ready: %s\n' "${TEST_DIR}"
