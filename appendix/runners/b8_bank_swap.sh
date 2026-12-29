#!/usr/bin/env bash
# =============================================================================
# Appendix item B8 -- bank-swap counterfactual on the misrouted examples.
#
# Reviewer point : #1/#2/#3/#4 all pressed on the directed regulariser: does the
#                  competition-aware training objective do anything, or is the
#                  gain entirely the router's?
#
# WHAT THIS PROVES THAT THE PAPER'S FT NUMBERS DO NOT
#   The main paper argues task-ID robustness indirectly, from an aggregate FT
#   drop (0.43 -> 0.05).  That comparison moves two things at once: a different
#   bank also produces a different forgetting trajectory, and FT mixes the RATE
#   of routing errors with their COST.  This runner holds the routing decision
#   FIXED -- one score cache, one argmax, one list of misrouted (example, expert)
#   pairs -- and varies ONLY which frozen expert bank answers those very same
#   examples: the composition-aware "full" bank versus the CE-only "base" bank.
#   Both banks are scored on exactly the same, commonly-covered examples, and the
#   discordant outcomes are fed to a paired McNemar exact test.
#   So the delta it reports is the COST of a routing error under each bank, with
#   the RATE algebraically removed.  That is the direct evidence for the paper's
#   "task-ID robustness" claim; the FT argument is a consequence of it, not a
#   substitute for it.
#
#   Direction matters and is not cosmetic.  old_to_new (default) selects the
#   examples routed to an expert trained LATER than their own task -- the lower
#   triangle, the only region the directed regulariser can act on, because a
#   teacher must already exist when the student trains.  new_to_old is the frozen
#   upper triangle and functions as a placebo: an effect there would indicate a
#   generic bank difference rather than the regulariser.  Run both before writing
#   the paragraph.
#
# Cost           : 0-GPU / T1.  Two cache lookups per selected example.  No model
#                  is loaded and nothing is generated.
#
# Required artifacts (checked by the preflight, BEFORE any work):
#   1. TWO completed runs, each with its own generation cache:
#        <full-run-dir>/outputs/pred_cache/<task>/expert_<idx>.jsonl   (full bank)
#        <base-run-dir>/outputs/pred_cache/<task>/expert_<idx>.jsonl   (CE-only)
#      plus <full-run-dir>/outputs/<T>-<last task>/predict_predictions.jsonl,
#      which supplies the references and the per-task example counts BOTH caches
#      are validated against (a length mismatch is a hard error, never a partial
#      join).  A (task, expert) pair missing from either bank is dropped from the
#      paired aggregate and reported as a GPU top-up entry for that bank.
#   2. A rank-0 routing-score cache: an .npz with one key "test::<task>" per task,
#      each of shape (N_task, T).  Produced by
#        python entrypoints/run_copula_rank_sweep.py --score-cache ...
#      whose own convention is <stat_router_run>/asa_score_cache_<order>.npz.
#   Nothing under outputs/ on the current machine satisfies any of this: both
#   pred_cache trees and the score cache have to be copied from the GPU machine.
#
# NOTE the invocation form.  analysis/misroute_bank_swap.py does
#        from copula_select_rank import _load_scores
#   which resolves only because Python puts the SCRIPT'S OWN directory (analysis/)
#   at the head of sys.path.  It must be run as a file path.  "python -m" from the
#   repository root would fail on that import -- analysis/ is a plain directory,
#   not a package.
#
# Writes         : <out-dir>/bank_swap_<order>_<direction>.json
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT
cd "${REPO_ROOT}"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${DIRECTION:=old_to_new}"
: "${SPLIT:=test}"
: "${RANK:=0}"
: "${RUN_ROOT:=${REPO_ROOT}/outputs/logs_and_outputs}"
: "${FULL_RUN_DIR:=}"
: "${BASE_RUN_DIR:=}"
: "${SCORE_CACHE:=}"
: "${OUT_DIR:=}"

usage() {
    cat <<'USAGE'
Usage: bash appendix/runners/b8_bank_swap.sh [options]

  --order ORDER         long_order3 | long_order4 | superni_order1 | superni_order2
                        (default: long_order4)
  --full-run-dir DIR    completed run holding the composition-aware bank's
                        outputs/pred_cache and final predict_predictions.jsonl
                        (default: outputs/logs_and_outputs/sigroute_t5l_<order>_s42)
  --base-run-dir DIR    completed run holding the CE-only bank's outputs/pred_cache
                        (default: outputs/logs_and_outputs/sigroute_t5l_<order>_ce_only_s42)
  --score-cache PATH    rank-0 routing-score .npz with keys "<split>::<task>"
                        (default: <full-run-dir>/asa_score_cache_<order>.npz)
  --direction DIR       old_to_new (default) | new_to_old | all
  --out-dir DIR         default: outputs/appendix/b8
  --help                this message
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDER="$2"; shift 2 ;;
        --full-run-dir) FULL_RUN_DIR="$2"; shift 2 ;;
        --base-run-dir) BASE_RUN_DIR="$2"; shift 2 ;;
        --score-cache) SCORE_CACHE="$2"; shift 2 ;;
        --direction) DIRECTION="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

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

if ! ORDER_INFO="$(resolve_order "${ORDER}")"; then
    printf '[ERROR] --order %s is not a known order (see src/sigroute/ablation/config.py ORDERS)\n' \
        "${ORDER}" >&2
    exit 2
fi
ORDER="${ORDER_INFO%%$'\n'*}"
TASKS_STR="${ORDER_INFO#*$'\n'}"
read -r -a TASKS <<< "${TASKS_STR}"
N_TASKS=${#TASKS[@]}
LAST_TASK="${TASKS[$((N_TASKS - 1))]}"

case "${DIRECTION}" in
    old_to_new|new_to_old|all) ;;
    *)
        printf '[ERROR] --direction must be old_to_new, new_to_old or all, got: %s\n' "${DIRECTION}" >&2
        exit 2
        ;;
esac

: "${FULL_RUN_DIR:=${RUN_ROOT}/sigroute_t5l_${ORDER}_s42}"
: "${BASE_RUN_DIR:=${RUN_ROOT}/sigroute_t5l_${ORDER}_ce_only_s42}"
: "${SCORE_CACHE:=${FULL_RUN_DIR}/asa_score_cache_${ORDER}.npz}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b8}"

# ---- preflight -------------------------------------------------------------
BANK_SWAP_PY="${REPO_ROOT}/analysis/misroute_bank_swap.py"
if [[ ! -f "${BANK_SWAP_PY}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${BANK_SWAP_PY}" >&2
    exit 2
fi
if [[ ! -f "${REPO_ROOT}/analysis/copula_select_rank.py" ]]; then
    printf '[ERROR] missing analysis/copula_select_rank.py -- misroute_bank_swap.py imports\n' >&2
    printf '[ERROR] _load_scores from it via the script-directory sys.path entry.\n' >&2
    exit 2
fi
if ! "${PYTHON_BIN}" -c 'import scipy.stats' >/dev/null 2>&1; then
    printf '[ERROR] scipy is not importable; misroute_bank_swap.py needs scipy.stats.binomtest\n' >&2
    printf '[ERROR] for the paired McNemar exact test.\n' >&2
    exit 2
fi

if [[ ! -f "${SCORE_CACHE}" ]]; then
    printf '[ERROR] missing routing-score cache: %s\n' "${SCORE_CACHE}" >&2
    printf '[ERROR] Build it with entrypoints/run_copula_rank_sweep.py --score-cache, or copy\n' >&2
    printf '[ERROR] it from the GPU machine.  It must hold one "%s::<task>" key per task.\n' "${SPLIT}" >&2
    exit 2
fi
for bank in full base; do
    if [[ "${bank}" == "full" ]]; then
        bank_dir="${FULL_RUN_DIR}"
    else
        bank_dir="${BASE_RUN_DIR}"
    fi
    if [[ ! -d "${bank_dir}" ]]; then
        printf '[ERROR] missing %s-bank run dir: %s\n' "${bank}" "${bank_dir}" >&2
        exit 2
    fi
    if [[ ! -d "${bank_dir}/outputs/pred_cache" ]]; then
        printf '[ERROR] missing %s-bank generation cache: %s/outputs/pred_cache\n' "${bank}" "${bank_dir}" >&2
        printf '[ERROR] B8 compares two banks by lookup; without both caches there is nothing\n' >&2
        printf '[ERROR] to compare and the paired test would silently degenerate.\n' >&2
        exit 2
    fi
done
FULL_FINAL_PRED="${FULL_RUN_DIR}/outputs/${N_TASKS}-${LAST_TASK}/predict_predictions.jsonl"
if [[ ! -f "${FULL_FINAL_PRED}" ]]; then
    printf '[ERROR] missing final-round predictions of the full bank: %s\n' "${FULL_FINAL_PRED}" >&2
    printf '[ERROR] Both PredCache instances are validated against the example counts in\n' >&2
    printf '[ERROR] that file, which is what makes the two banks index-comparable.\n' >&2
    exit 2
fi

mkdir -p "${OUT_DIR}"

run_py() {
    printf '[cmd] OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

OUT_JSON="${OUT_DIR}/bank_swap_${ORDER}_${DIRECTION}.json"

printf '[b8] order=%s  direction=%s  rank=%s  split=%s\n' "${ORDER}" "${DIRECTION}" "${RANK}" "${SPLIT}"
printf '[b8] full bank (composition-aware) = %s\n' "${FULL_RUN_DIR}"
printf '[b8] base bank (CE-only)           = %s\n' "${BASE_RUN_DIR}"
printf '[b8] score cache                   = %s\n' "${SCORE_CACHE}"

run_py "${PYTHON_BIN}" "${BANK_SWAP_PY}" \
    --order "${ORDER}" \
    --rank "${RANK}" \
    --direction "${DIRECTION}" \
    --split "${SPLIT}" \
    --baseline-score-cache "${SCORE_CACHE}" \
    --full-bank-run-dir "${FULL_RUN_DIR}" \
    --base-bank-run-dir "${BASE_RUN_DIR}" \
    --output "${OUT_JSON}"

printf '\n[b8] wrote %s\n' "${OUT_JSON}"
printf '[b8] Before quoting delta_em: check topup_pairs in the report.  Examples not\n'
printf '[b8] covered by BOTH banks are excluded from the paired aggregate, so a large\n'
printf '[b8] top-up list means the two banks were compared on a subset.\n'
printf '[b8] Run --direction new_to_old as the placebo arm before writing the paragraph.\n'
