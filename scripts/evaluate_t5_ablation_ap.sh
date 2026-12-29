#!/usr/bin/env bash
# Run ONE crossed T5-Large ablation row on held-out test.json and print AP/FT.
# This is generation-only evaluation: no training and no test.npz dependency.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ARTIFACT_DIR="${ARTIFACT_DIR:-${REPO_ROOT}/ablation_t5_large}"
# Refactor leftover: the run root moved to <root>/outputs/logs_and_outputs. The
# symlinks registered below must land where run_t5_ablation_study.py and
# summarize_ablations read them from.
LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/outputs/logs_and_outputs}"
MODEL=""
ORDER=""
ROW=""
GPU_IDS="0"
EVAL_BSZ="8"
FULL_RUN=""
ALLOW_LEGACY_FULL=0
PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
    printf 'Usage: bash %s --model /path/to/t5-large --order 1|2 --row ROW [--artifact-dir DIR] [--gpu-ids 0] [--eval-bsz 8]\n' "$0"
    printf 'ROW: no_c1 | no_c2 | no_c1_no_c2 | gaussian | no_topology | no_rarity | no_boundary\n'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --order) ORDER="$2"; shift 2 ;;
        --row|--ablation) ROW="$2"; shift 2 ;;
        --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
        --gpu-ids) GPU_IDS="$2"; shift 2 ;;
        --eval-bsz) EVAL_BSZ="$2"; shift 2 ;;
        --full-run) FULL_RUN="$2"; shift 2 ;;
        --allow-legacy-full) ALLOW_LEGACY_FULL=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "${MODEL}" ]] || { printf '[ERROR] --model is required\n' >&2; exit 2; }
[[ "${ORDER}" == "1" || "${ORDER}" == "2" ]] || { printf '[ERROR] --order must be 1 or 2\n' >&2; exit 2; }
case "${ROW}" in
    no_c1|no_c2|no_c1_no_c2|gaussian|no_topology|no_rarity|no_boundary) ;;
    *) printf '[ERROR] invalid --row: %s\n' "${ROW}" >&2; usage >&2; exit 2 ;;
esac
[[ -d "${ARTIFACT_DIR}" ]] || { printf '[ERROR] artifact dir missing: %s\n' "${ARTIFACT_DIR}" >&2; exit 1; }

ARTIFACT_DIR="$(cd "${ARTIFACT_DIR}" && pwd)"
ORDER_KEY="superni_order${ORDER}"
SUFFIX="t5l_superni_order${ORDER}_s42"
DEFAULT_FULL_RUN="sigroute_${SUFFIX}"
[[ -n "${FULL_RUN}" ]] || FULL_RUN="${DEFAULT_FULL_RUN}"

case "${ROW}" in
    no_c1|gaussian|no_topology) EXPERT_RUN="${FULL_RUN}" ;;
    no_c2|no_c1_no_c2) EXPERT_RUN="sigroute_bank_ce_only_${SUFFIX}" ;;
    no_rarity) EXPERT_RUN="sigroute_bank_no_rarity_${SUFFIX}" ;;
    no_boundary) EXPERT_RUN="sigroute_bank_no_boundary_${SUFFIX}" ;;
esac
case "${ROW}" in
    no_c1|no_c1_no_c2) ROUTER_RUN="sigroute_router_simple_${SUFFIX}" ;;
    gaussian) ROUTER_RUN="sigroute_router_gaussian_score_${SUFFIX}" ;;
    no_topology) ROUTER_RUN="sigroute_router_no_topology_witness_${SUFFIX}" ;;
    no_c2|no_rarity|no_boundary) ROUTER_RUN="sigroute_router_full_offline_${SUFFIX}" ;;
esac
EVAL_RUN="sigroute_abl_${ROW}_${SUFFIX}"

find_source() {
    local run_name="$1" direct="${ARTIFACT_DIR}/${run_name}"
    if [[ -d "${LOG_ROOT}/${run_name}" ]]; then
        (cd "${LOG_ROOT}/${run_name}" && pwd)
        return
    fi
    if [[ -d "${direct}" ]]; then
        (cd "${direct}" && pwd)
        return
    fi
    local -a matches=()
    while IFS= read -r path; do matches+=("${path}"); done < <(
        find "${ARTIFACT_DIR}" -type d -name "${run_name}" -prune | sort
    )
    if [[ ${#matches[@]} -ne 1 ]]; then
        printf '[ERROR] expected exactly one folder named %s under %s; found %d\n' \
            "${run_name}" "${ARTIFACT_DIR}" "${#matches[@]}" >&2
        return 1
    fi
    (cd "${matches[0]}" && pwd)
}

register_source() {
    local run_name="$1" source target
    source="$(find_source "${run_name}")"
    target="${LOG_ROOT}/${run_name}"
    mkdir -p "${LOG_ROOT}"
    if [[ -L "${target}" ]]; then
        if [[ -d "${target}" && "$(cd "${target}" && pwd)" == "${source}" ]]; then
            return
        fi
        ln -sfn "${source}" "${target}"
        printf '[AP-eval] repaired symlink: %s -> %s\n' "${run_name}" "${source}"
    elif [[ -e "${target}" ]]; then
        [[ "$(cd "${target}" && pwd)" == "${source}" ]] || {
            printf '[ERROR] refusing to replace real path: %s\n' "${target}" >&2
            exit 1
        }
    else
        ln -s "${source}" "${target}"
        printf '[AP-eval] linked: %s -> %s\n' "${run_name}" "${source}"
    fi
}

check_payloads() {
    local run_name="$1" role="$2" root="${LOG_ROOT}/${run_name}" file count
    if [[ "${role}" == "expert" ]]; then file="lora_weights_A.pt"; else file="tbdpen_stats.npz"; fi
    count="$(find "${root}/outputs" -type f -name "${file}" -size +255c | wc -l | tr -d ' ')"
    [[ "${count}" -eq 15 ]] || {
        printf '[ERROR] %s %s has %s/15 real payloads (%s). Git-LFS pointers do not count.\n' \
            "${role}" "${run_name}" "${count}" "${file}" >&2
        exit 1
    }
    if [[ "${role}" == "expert" ]]; then
        count="$(find "${root}/outputs" -type f -name lora_weights_B.pt -size +255c | wc -l | tr -d ' ')"
        [[ "${count}" -eq 15 ]] || { printf '[ERROR] expert %s has %s/15 real lora_weights_B.pt\n' "${run_name}" "${count}" >&2; exit 1; }
    else
        count="$(find "${root}/outputs" -type f -name tbdpen_energy.pt -size +255c | wc -l | tr -d ' ')"
        [[ "${count}" -eq 15 ]] || { printf '[ERROR] router %s has %s/15 real tbdpen_energy.pt\n' "${run_name}" "${count}" >&2; exit 1; }
    fi
}

register_source "${EXPERT_RUN}"
register_source "${ROUTER_RUN}"
check_payloads "${EXPERT_RUN}" expert
check_payloads "${ROUTER_RUN}" router

CMD=(
    "${PYTHON_BIN}" "${REPO_ROOT}/entrypoints/run_t5_ablation_study.py"
    --stage evaluate
    --order "${ORDER_KEY}"
    --ablation "${ROW}"
    --model "${MODEL}"
    # Refactor leftover: benchmark moved to <root>/data/CL_Benchmark.
    --data-dir "${REPO_ROOT}/data/CL_Benchmark"
    --gpu-ids "${GPU_IDS}"
    --eval-bsz "${EVAL_BSZ}"
)
if [[ "${FULL_RUN}" != "${DEFAULT_FULL_RUN}" ]]; then
    CMD+=("--full-run-o${ORDER}" "${FULL_RUN}")
fi
[[ "${ALLOW_LEGACY_FULL}" -eq 1 ]] && CMD+=(--allow-legacy-full)

printf '[AP-eval] generation-only: row=%s order=O%s expert=%s router=%s\n' \
    "${ROW}" "${ORDER}" "${EXPERT_RUN}" "${ROUTER_RUN}"
"${CMD[@]}"

"${PYTHON_BIN}" -c \
    'import sys; from pathlib import Path; from src.sigroute.evaluation.summarize_ablations import _load_metrics; m=_load_metrics(Path(sys.argv[1]), sys.argv[2], sys.argv[3]); print("[AP-eval] RESULT: AP={AP:.3f}  FT={FT:.3f}  Fwt={Fwt:.3f}  BWT={BWT:.3f}".format(**m))' \
    "${LOG_ROOT}" "${EVAL_RUN}" "${ORDER_KEY}"
