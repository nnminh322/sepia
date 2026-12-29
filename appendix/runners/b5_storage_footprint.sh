#!/usr/bin/env bash
# =============================================================================
# Appendix item B5 — persistent-state footprint, measured and projected.
#
# Reviewer point answered: #3 asks concretely what the signature bank costs at
#   T=100, d=4096, K=10, r=16, and #1/#2/#4 ask the same scaling question in
#   looser terms. Two halves, deliberately kept apart:
#     MEASURED  — analysis/cost_footprint.py walks the stored router directory
#                 and reports the real byte count on disk for the configuration
#                 that was actually run, plus the O(K*d) vs O(n*d) contrast
#                 against replaying raw embeddings.
#     PROJECTED — a closed-form table over (T, d, K, r) triples. This is
#                 ARITHMETIC, NOT A MEASUREMENT. Nothing at T=100 or T=300 was
#                 ever run. The appendix text must label the table the same way;
#                 presenting a closed formula as an experiment is exactly the
#                 kind of thing the reviewers are already suspicious of.
#
#   The projection uses the formula from the complexity section:
#       |S| = M_T * d * (1 + r) * 4 bytes,   M_T = T * K components
#   i.e. per component one d-vector of location plus the rank-r dependence
#   basis, in float32. The replay column is the counterfactual of keeping the
#   raw embeddings instead: T * avg_n * d * 4 bytes. Both are exact given the
#   inputs; neither says anything about whether routing still WORKS at T=300 --
#   that question belongs to appendix item B1, which measures the error curve.
#
# COST: 0-GPU, seconds. Reads file sizes; does not load a model.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (checked by the preflight):
#   1. --router-dir: the stored router/signature directory whose bytes are
#      counted, e.g. <run>/outputs/15-<last_task>/saved_weights. It has to be
#      copied from the GPU machine; outputs/ is gitignored.
#   2. --log (optional): a training log, only used to pull the [DR] lines for
#      the DR-overhead note. Omit it and that section reports "DR off, or --log
#      not given" instead of failing.
#   No embeddings and no pred_cache are needed.
#
# Usage examples:
#   bash appendix/runners/b5_storage_footprint.sh \
#       --router-dir outputs/logs_and_outputs/<run>/outputs/15-yahoo/saved_weights
#   bash appendix/runners/b5_storage_footprint.sh --router-dir <dir> \
#       --project 15:1024:5:8 --project 100:4096:10:16
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b5}"
: "${MEASURED_D:=1024}"
: "${MEASURED_K:=5}"
: "${AVG_N:=800}"

FOOTPRINT="${REPO_ROOT}/analysis/cost_footprint.py"
ROUTER_DIR=""
TRAIN_LOG=""
PROJECTIONS=()

usage() {
    sed -n '2,42p' "$0"
    cat <<USAGE

Usage: bash appendix/runners/b5_storage_footprint.sh --router-dir DIR [options]

  --router-dir DIR   stored router/signature directory to measure (required)
  --log PATH         training log to scan for [DR] lines (optional)
  --d INT            embedding dim of the MEASURED configuration (default: ${MEASURED_D})
  --k INT            component budget of the MEASURED configuration (default: ${MEASURED_K})
  --avg-n INT        avg train samples/task for the replay contrast (default: ${AVG_N})
  --project T:d:K:r  repeatable projection row. Defaults, if none given:
                       15:1024:5:8     the paper's measured configuration
                       100:4096:10:16  the configuration reviewer #3 asked for
                       300:4096:10:16  a 300-task row
  --out-dir DIR      report directory (default: ${OUT_DIR})
  --python BIN       python interpreter (default: ${PYTHON_BIN})
  -h, --help         this text
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --router-dir) ROUTER_DIR="$2"; shift 2 ;;
        --log) TRAIN_LOG="$2"; shift 2 ;;
        --d) MEASURED_D="$2"; shift 2 ;;
        --k) MEASURED_K="$2"; shift 2 ;;
        --avg-n) AVG_N="$2"; shift 2 ;;
        --project) PROJECTIONS+=("$2"); shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage; exit 2 ;;
    esac
done

if [[ ${#PROJECTIONS[@]} -eq 0 ]]; then
    PROJECTIONS=(15:1024:5:8 100:4096:10:16 300:4096:10:16)
fi

# ── preflight ────────────────────────────────────────────────────────────────
if [[ ! -f "${FOOTPRINT}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${FOOTPRINT}" >&2
    exit 2
fi
if [[ -z "${ROUTER_DIR}" ]]; then
    printf '[ERROR] --router-dir is required: the measured half needs a real stored router.\n' >&2
    printf '        Example: --router-dir outputs/logs_and_outputs/<run>/outputs/15-<last_task>/saved_weights\n' >&2
    exit 2
fi
if [[ ! -d "${ROUTER_DIR}" ]]; then
    printf '[ERROR] missing router directory: %s\n' "${ROUTER_DIR}" >&2
    printf '        outputs/ is gitignored; copy the checkpoint from the GPU machine.\n' >&2
    exit 2
fi
if [[ -n "${TRAIN_LOG}" && ! -f "${TRAIN_LOG}" ]]; then
    printf '[ERROR] missing training log: %s\n' "${TRAIN_LOG}" >&2
    exit 2
fi
for spec in "${PROJECTIONS[@]}"; do
    case "${spec}" in
        [0-9]*:[0-9]*:[0-9]*:[0-9]*) ;;
        *)
            printf '[ERROR] --project must be T:d:K:r with positive integers; got %s\n' "${spec}" >&2
            exit 2
            ;;
    esac
done

mkdir -p "${OUT_DIR}"

export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

# ── measured half ────────────────────────────────────────────────────────────
MEASURED_LOG="${OUT_DIR}/cost_footprint_measured.txt"
FOOTPRINT_ARGS=(--router_dir "${ROUTER_DIR}" --d "${MEASURED_D}" --K "${MEASURED_K}" --avg_n "${AVG_N}")
if [[ -n "${TRAIN_LOG}" ]]; then
    FOOTPRINT_ARGS+=(--log "${TRAIN_LOG}")
fi
printf '[b5] $ %s %s %s\n\n' "${PYTHON_BIN}" "${FOOTPRINT}" "${FOOTPRINT_ARGS[*]}"
"${PYTHON_BIN}" "${FOOTPRINT}" "${FOOTPRINT_ARGS[@]}" 2>&1 | tee "${MEASURED_LOG}"

# ── projected half (arithmetic only) ─────────────────────────────────────────
PROJECTION_TSV="${OUT_DIR}/storage_projection.tsv"
printf '\n'
printf '===========================================================================\n'
printf '[b5] CLOSED-FORM PROJECTION -- ARITHMETIC, NOT A MEASUREMENT.\n'
printf '     |S| = M_T * d * (1 + r) * 4 bytes with M_T = T * K components.\n'
printf '     replay = T * %s * d * 4 bytes (raw embeddings kept instead).\n' "${AVG_N}"
printf '     No run beyond the measured configuration exists; these rows are\n'
printf '     accounting, and the appendix caption must say so.\n'
printf '===========================================================================\n'

{
    printf 'T\td\tK\tr\tcomponents\tsignature_bytes\tsignature_MB\treplay_bytes\treplay_MB\tcompression_x\n'
    for spec in "${PROJECTIONS[@]}"; do
        printf '%s\n' "${spec}" | awk -v avg_n="${AVG_N}" -F: '{
            T = $1 + 0; d = $2 + 0; K = $3 + 0; r = $4 + 0;
            components = T * K;
            sig = components * d * (1 + r) * 4;
            replay = T * avg_n * d * 4;
            printf "%d\t%d\t%d\t%d\t%d\t%d\t%.2f\t%d\t%.2f\t%.2f\n",
                T, d, K, r, components, sig, sig / 1e6, replay, replay / 1e6,
                (sig > 0 ? replay / sig : 0);
        }'
    done
} > "${PROJECTION_TSV}"

printf '\n%4s %6s %4s %4s %11s %16s %11s %16s %11s %9s\n' \
    T d K r components sig_bytes sig_MB replay_bytes replay_MB ratio
printf -- '---------------------------------------------------------------------------------------------------------\n'
tail -n +2 "${PROJECTION_TSV}" | while IFS=$'\t' read -r T d K r comps sig sig_mb replay replay_mb ratio; do
    printf '%4s %6s %4s %4s %11s %16s %11s %16s %11s %9s\n' \
        "${T}" "${d}" "${K}" "${r}" "${comps}" "${sig}" "${sig_mb}" "${replay}" "${replay_mb}" "${ratio}"
done

printf '\n[b5] DONE.\n'
printf '[b5]   measured  : %s\n' "${MEASURED_LOG}"
printf '[b5]   projection: %s\n' "${PROJECTION_TSV}"
printf '[b5] Reminder for the write-up: the measured row is the only empirical one.\n'
printf '     The projected rows answer "how much disk", not "does it still route" --\n'
printf '     that second question is appendix item B1.\n'
