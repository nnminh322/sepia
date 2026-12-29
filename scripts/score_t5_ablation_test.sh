#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ARTIFACT_DIR="${REPO_ROOT}/ablation_t5_large"
EMBEDDING_DIR=""
OUT_DIR="${REPO_ROOT}/ablation_routing_test"
PYTHON_BIN="${PYTHON_BIN:-python}"

printf '[NOTE] This script reports routing accuracy only, NOT AP/FT.\n'
printf '[NOTE] For AP/FT use: bash scripts/evaluate_t5_ablation_ap.sh --help\n'

while [[ $# -gt 0 ]]; do
    case "$1" in
        --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
        --embedding-dir) EMBEDDING_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        -h|--help)
            printf 'Usage: bash %s [--artifact-dir DIR] [--embedding-dir DIR] [--out-dir DIR]\n' "$0"
            exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

if [[ -z "${EMBEDDING_DIR}" ]]; then
    EMBEDDING_DIR="${ARTIFACT_DIR}/embeddings_t5/t5-large/SuperNI"
fi

"${PYTHON_BIN}" "${REPO_ROOT}/entrypoints/run_t5_ablation_routing_test.py" \
    --artifact-dir "${ARTIFACT_DIR}" \
    --embedding-dir "${EMBEDDING_DIR}" \
    --out-dir "${OUT_DIR}" \
    --device cpu

printf '[OK] Test summary: %s/SUMMARY_TEST.txt\n' "${OUT_DIR}"
