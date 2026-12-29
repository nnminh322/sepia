#!/usr/bin/env bash
# Consolidate six independently trained T5 expert runs and build all lightweight
# O1/O2 router ablations. No T5 expert is trained by this script.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ARTIFACT_DIR="${REPO_ROOT}/ablation_folder"
EMBEDDING_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python}"
DRY_RUN=0
ALLOW_PARTIAL=0

usage() {
    sed -n '2,18p' "$0"
    printf '\nUsage: bash %s [--artifact-dir DIR] [--embedding-dir DIR] [--python PYTHON] [--allow-partial] [--dry-run]\n' "$0"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
        --embedding-dir) EMBEDDING_DIR="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --allow-partial) ALLOW_PARTIAL=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

[[ -d "${ARTIFACT_DIR}" ]] || {
    printf '[ERROR] artifact directory does not exist: %s\n' "${ARTIFACT_DIR}" >&2
    exit 1
}
ARTIFACT_DIR="$(cd "${ARTIFACT_DIR}" && pwd)"

find_unique_dir() {
    local root="$1" name="$2" label="$3"
    local -a matches=()
    while IFS= read -r path; do
        matches+=("${path}")
    done < <(find "${root}" -type d -name "${name}" -prune | sort)
    if [[ ${#matches[@]} -eq 0 && ${ALLOW_PARTIAL} -eq 1 ]]; then
        printf '[folder-suite] WARNING: missing %s %s; skipping for now\n' \
            "${label}" "${name}" >&2
        return 1
    fi
    if [[ ${#matches[@]} -ne 1 ]]; then
        printf '[ERROR] expected exactly one %s named %s under %s; found %d\n' \
            "${label}" "${name}" "${root}" "${#matches[@]}" >&2
        if [[ ${#matches[@]} -gt 0 ]]; then
            printf '  %s\n' "${matches[@]}" >&2
        fi
        exit 1
    fi
    printf '%s\n' "${matches[0]}"
}

if [[ -z "${EMBEDDING_DIR}" ]]; then
    local_embedding_name="SuperNI"
    embedding_matches=()
    while IFS= read -r path; do
        case "${path}" in
            */embeddings_t5/t5-large/SuperNI) embedding_matches+=("${path}") ;;
        esac
    done < <(find "${ARTIFACT_DIR}" -type d -name "${local_embedding_name}" | sort)
    if [[ ${#embedding_matches[@]} -ne 1 ]]; then
        printf '[ERROR] expected one */embeddings_t5/t5-large/SuperNI under %s; found %d\n' \
            "${ARTIFACT_DIR}" "${#embedding_matches[@]}" >&2
        printf 'Pass --embedding-dir explicitly when several copies exist.\n' >&2
        exit 1
    fi
    EMBEDDING_DIR="${embedding_matches[0]}"
fi
[[ -d "${EMBEDDING_DIR}" ]] || {
    printf '[ERROR] embedding directory does not exist: %s\n' "${EMBEDDING_DIR}" >&2
    exit 1
}
EMBEDDING_DIR="$(cd "${EMBEDDING_DIR}" && pwd)"

# Refactor leftover: the run root moved to <root>/outputs/logs_and_outputs. The
# links written here are read back by evaluate_t5_ablation_ap.sh and by
# metrics_cl.py, both of which resolve outputs/logs_and_outputs.
LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/outputs/logs_and_outputs}"
mkdir -p "${LOG_ROOT}"

link_run() {
    local source="$1" name="$2"
    local destination="${LOG_ROOT}/${name}"   # tách dòng: bash 3.2 (macOS) expand cả lệnh local trước khi gán
    if [[ -L "${destination}" ]]; then
        local current
        current="$(readlink "${destination}")"
        if [[ "${current}" != /* ]]; then
            current="$(cd "$(dirname "${destination}")" && cd "$(dirname "${current}")" && pwd)/$(basename "${current}")"
        fi
        if [[ "${current}" == "${source}" ]]; then
            printf '[folder-suite] compatible link exists: %s\n' "${destination}"
            return
        fi
        printf '[ERROR] link already points elsewhere: %s\n' "${destination}" >&2
        exit 1
    fi
    if [[ -e "${destination}" ]]; then
        printf '[ERROR] refusing to replace existing run: %s\n' "${destination}" >&2
        exit 1
    fi
    ln -s "${source}" "${destination}"
    printf '[folder-suite] linked %s -> %s\n' "${name}" "${source}"
}

EXPERT_KEYS=(bank_ce_only bank_no_rarity bank_no_boundary)
FOUND_EXPERTS=0
for order_number in 1 2; do
    for expert_key in "${EXPERT_KEYS[@]}"; do
        run_name="sigroute_${expert_key}_t5l_superni_order${order_number}_s42"
        if ! run_path="$(find_unique_dir "${ARTIFACT_DIR}" "${run_name}" "expert run")"; then
            continue
        fi
        FOUND_EXPERTS=$((FOUND_EXPERTS + 1))
        if [[ ${DRY_RUN} -eq 0 ]]; then
            link_run "${run_path}" "${run_name}"
        else
            printf '[DRY-RUN] expert %s -> %s\n' "${run_name}" "${run_path}"
        fi
    done
done

build_router() {
    local order="$1" variant="$2" run_name="$3" bootstrap_name="${4:-}"
    command=(
        "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/ablation/router_build.py"
        --order "${order}"
        --variant "${variant}"
        --embedding-dir "${EMBEDDING_DIR}"
        --run-dir "${ARTIFACT_DIR}/${run_name}"
        --seed 42
        --signature-max-samples 0
        --residual-max-samples 500
        --device cpu
    )
    if [[ -n "${bootstrap_name}" ]]; then
        command+=(--bootstrap-run-dir "${ARTIFACT_DIR}/${bootstrap_name}")
    fi
    if [[ ${DRY_RUN} -eq 1 ]]; then
        command+=(--dry-run)
    fi
    printf '[folder-suite] build %s (%s)\n' "${run_name}" "${variant}"
    "${command[@]}"
    if [[ ${DRY_RUN} -eq 0 ]]; then
        [[ -d "${ARTIFACT_DIR}/${run_name}" ]] || {
            printf '[ERROR] router builder did not create: %s\n' \
                "${ARTIFACT_DIR}/${run_name}" >&2
            exit 1
        }
        link_run "${ARTIFACT_DIR}/${run_name}" "${run_name}"
    fi
}

for order_number in 1 2; do
    order="superni_order${order_number}"
    suffix="t5l_superni_order${order_number}_s42"
    full_name="sigroute_router_full_offline_${suffix}"
    build_router "${order}" full "${full_name}"
    build_router "${order}" simple "sigroute_router_simple_${suffix}"
    build_router "${order}" gaussian_score "sigroute_router_gaussian_score_${suffix}" "${full_name}"
    build_router "${order}" no_topology_witness \
        "sigroute_router_no_topology_witness_${suffix}" "${full_name}"
done

printf '\n[folder-suite] DONE: %d/6 expert runs linked; all O1/O2 routers built.\n' \
    "${FOUND_EXPERTS}"
if [[ ${FOUND_EXPERTS} -lt 6 ]]; then
    printf '[folder-suite] Partial suite: rerun this command after adding the missing expert run.\n'
fi
printf '[folder-suite] No T5 expert training was executed.\n'
