#!/usr/bin/env bash
# =============================================================================
# Appendix item B7 -- the oracle gap and its two-factor decomposition.
#
# Reviewer point : #1/#3/#4 asked for a routing failure-mode analysis; all four
#                  reviews praised the risk decomposition of Eq. 1 in the main
#                  paper.  Nobody has measured it.
#
# WHY THIS MATTERS MORE THAN IT LOOKS
#   Eq. 1 factorises the loss a router pays relative to task-ID oracle inference
#   into a sum over non-oracle experts of
#         Pr[route = t | U = u]  x  (conditional loss increase given that route)
#   -- HOW OFTEN a wrong expert is chosen times WHAT that choice COSTS.  As
#   printed, that identity is a motivating rearrangement: it is true by
#   definition and carries no measurement.  analysis/oracle_gap.py is the only
#   script in this repository that reports both factors, per task, on real data,
#   against a real cached expert bank.  Running it is what turns Eq. 1 from
#   decoration into evidence -- and it is also what tells the reader which of
#   the two factors the method actually attacks (SigRoute lowers the rate; the
#   directed regulariser is the part aimed at the cost).
#
#   The two halves are deliberately run together and must be read together:
#     * predict_ap.py --oracle    gives the CEILING (every task scored by its own
#                                 expert) and the headroom oracle - full run;
#     * oracle_gap.py             gives the DECOMPOSITION of that headroom into
#                                 per-task misroute_rate x conditional_gap, plus
#                                 the actual per-task gap next to the product so
#                                 a reader can see how much of it the two factors
#                                 account for.  It is an approximation, not an
#                                 algebraic identity (covered-only denominators
#                                 differ per task) -- the script says so and the
#                                 appendix text must repeat it.
#
# Cost           : 0-GPU / T1.  Pure lookup: routing decisions over cached test
#                  embeddings joined by index against cached generations.  No
#                  model is loaded, nothing is generated.
#
# Required artifacts (checked by the preflight, BEFORE any work):
#   1. A COMPLETED run holding the frozen expert bank:
#        <run-dir>/outputs/pred_cache/<task>/expert_<idx>.jsonl
#        <run-dir>/outputs/<T>-<last task>/predict_predictions.jsonl
#      The second file supplies the references and the per-task example counts;
#      the caches are validated against those counts and a length mismatch is a
#      hard error, never a partial join.
#   2. The final router checkpoint: <router-dir>/tbdpen_stats.npz
#   3. Held-out embeddings: <emb-dir>/<task>/test.npz for every task of --order.
#      Current machine: data/embeddings_t5/t5-large/Long_Sequence holds train.npz
#      ONLY, and outputs/ has no pred_cache at all -- B7 needs both copied from
#      the GPU machine first.
#
# NOTE on --metric: predict_ap.py takes --metric {em,rougeL}, but
#   analysis/oracle_gap.py scores with exact_match_score unconditionally (it has
#   no --metric flag).  On SuperNI the ceiling half is therefore ROUGE-L while
#   the decomposition half is EM.  The runner refuses to hide that: it prints a
#   loud warning and stamps the mismatch in the log.
#
# Writes         : <out-dir>/oracle_ceiling_<order>.json   (predict_ap --oracle)
#                  <out-dir>/oracle_gap_<order>.json       (decomposition)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT
cd "${REPO_ROOT}"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${METRIC:=em}"
: "${SPLIT:=test}"
: "${RUN_ROOT:=${REPO_ROOT}/outputs/logs_and_outputs}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${RUN_DIR:=}"
: "${ROUTER_DIR:=}"
: "${EMB_DIR:=}"
: "${OUT_DIR:=}"

usage() {
    cat <<'USAGE'
Usage: bash appendix/runners/b7_oracle_gap.sh [options]

  --run-dir DIR      completed run holding outputs/pred_cache and the final
                     round's predict_predictions.jsonl
                     (default: outputs/logs_and_outputs/sigroute_t5l_<order>_s42)
  --order ORDER      long_order3 | long_order4 | superni_order1 | superni_order2
                     (default: long_order4)
  --router-dir DIR   final router checkpoint holding tbdpen_stats.npz
                     (default: <run-dir>/outputs/<T>-<last task>/saved_weights)
  --emb-dir DIR      <root>/<benchmark> holding <task>/test.npz
                     (default: data/embeddings_t5/t5-large/<benchmark of --order>)
  --metric METRIC    em | rougeL -- applies to the ORACLE CEILING half only;
                     analysis/oracle_gap.py is exact-match by construction
                     (default: em)
  --out-dir DIR      default: outputs/appendix/b7
  --help             this message
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --order) ORDER="$2"; shift 2 ;;
        --router-dir) ROUTER_DIR="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --metric) METRIC="$2"; shift 2 ;;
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

case "${ORDER}" in
    long_order*) BENCHMARK="Long_Sequence" ;;
    superni_order*) BENCHMARK="SuperNI" ;;
    *) printf '[ERROR] cannot map order %s to a benchmark directory\n' "${ORDER}" >&2; exit 2 ;;
esac

: "${RUN_DIR:=${RUN_ROOT}/sigroute_t5l_${ORDER}_s42}"
: "${ROUTER_DIR:=${RUN_DIR}/outputs/${N_TASKS}-${LAST_TASK}/saved_weights}"
: "${EMB_DIR:=${EMB_ROOT}/${BENCHMARK}}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b7}"

case "${METRIC}" in
    em|rougeL) ;;
    *) printf '[ERROR] --metric must be em or rougeL, got: %s\n' "${METRIC}" >&2; exit 2 ;;
esac

# ---- preflight -------------------------------------------------------------
PREDICT_AP_PY="${REPO_ROOT}/src/sigroute/ablation/predict_ap.py"
ORACLE_GAP_PY="${REPO_ROOT}/analysis/oracle_gap.py"
for required in "${PREDICT_AP_PY}" "${ORACLE_GAP_PY}"; do
    if [[ ! -f "${required}" ]]; then
        printf '[ERROR] missing analysis script: %s\n' "${required}" >&2
        exit 2
    fi
done

FINAL_PRED="${RUN_DIR}/outputs/${N_TASKS}-${LAST_TASK}/predict_predictions.jsonl"
PRED_CACHE="${RUN_DIR}/outputs/pred_cache"
if [[ ! -d "${RUN_DIR}" ]]; then
    printf '[ERROR] missing run dir: %s\n' "${RUN_DIR}" >&2
    exit 2
fi
if [[ ! -d "${PRED_CACHE}" ]]; then
    printf '[ERROR] missing generation cache: %s\n' "${PRED_CACHE}" >&2
    printf '[ERROR] B7 is a pure lookup over outputs/pred_cache/<task>/expert_<idx>.jsonl;\n' >&2
    printf '[ERROR] copy that directory from the GPU machine before running this item.\n' >&2
    exit 2
fi
if [[ ! -f "${FINAL_PRED}" ]]; then
    printf '[ERROR] missing final-round predictions: %s\n' "${FINAL_PRED}" >&2
    printf '[ERROR] That file supplies the references and the per-task example counts\n' >&2
    printf '[ERROR] every cache lookup is validated against.\n' >&2
    exit 2
fi
if [[ ! -f "${ROUTER_DIR}/tbdpen_stats.npz" ]]; then
    printf '[ERROR] missing router checkpoint: %s/tbdpen_stats.npz\n' "${ROUTER_DIR}" >&2
    printf '[ERROR] TBDPENRouter.load silently no-ops on a missing directory, so this\n' >&2
    printf '[ERROR] check exists to keep an empty router from being scored as a result.\n' >&2
    exit 2
fi
if [[ ! -d "${EMB_DIR}" ]]; then
    printf '[ERROR] missing embedding directory: %s\n' "${EMB_DIR}" >&2
    exit 2
fi
for task in "${TASKS[@]}"; do
    if [[ ! -f "${EMB_DIR}/${task}/${SPLIT}.npz" ]]; then
        printf '[ERROR] missing embeddings: %s\n' "${EMB_DIR}/${task}/${SPLIT}.npz" >&2
        printf '[ERROR] pred_cache rows are test-indexed, so only the test split can be joined.\n' >&2
        exit 2
    fi
done

mkdir -p "${OUT_DIR}"

if [[ "${METRIC}" != "em" ]]; then
    printf '[WARN] ============================================================\n' >&2
    printf '[WARN] --metric %s applies to the ORACLE CEILING half only.\n' "${METRIC}" >&2
    printf '[WARN] analysis/oracle_gap.py calls exact_match_score unconditionally,\n' >&2
    printf '[WARN] so its conditional_gap / actual_gap columns are EXACT MATCH even\n' >&2
    printf '[WARN] here.  Do not report the two halves as one metric.\n' >&2
    printf '[WARN] ============================================================\n' >&2
fi

run_py() {
    printf '[cmd] OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

CEILING_JSON="${OUT_DIR}/oracle_ceiling_${ORDER}.json"
GAP_JSON="${OUT_DIR}/oracle_gap_${ORDER}.json"

printf '[b7] order=%s  tasks=%d  metric=%s\n' "${ORDER}" "${N_TASKS}" "${METRIC}"
printf '[b7] run_dir=%s\n' "${RUN_DIR}"
printf '[b7] router_dir=%s\n' "${ROUTER_DIR}"
printf '[b7] emb_dir=%s\n' "${EMB_DIR}"

printf '\n[b7] ---- 1/2 oracle ceiling (diagonal of the generation cache) ----\n'
run_py "${PYTHON_BIN}" -m src.sigroute.ablation.predict_ap \
    --run_dir "${RUN_DIR}" \
    --order "${ORDER}" \
    --oracle \
    --metric "${METRIC}" \
    --out "${CEILING_JSON}"

printf '\n[b7] ---- 2/2 two-factor decomposition of the gap (Eq. 1) ----\n'
run_py "${PYTHON_BIN}" "${ORACLE_GAP_PY}" \
    --run_dir "${RUN_DIR}" \
    --order "${ORDER}" \
    --router_dir "${ROUTER_DIR}" \
    --emb_dir "${EMB_DIR}" \
    --split "${SPLIT}" \
    --out "${GAP_JSON}"

printf '\n[b7] done\n'
printf '[b7]   ceiling      %s\n' "${CEILING_JSON}"
printf '[b7]   decomposition %s\n' "${GAP_JSON}"
printf '[b7] Read the gpu_topup / coverage sections of both reports before quoting a\n'
printf '[b7] number: any (task, expert) pair absent from pred_cache is EXCLUDED from the\n'
printf '[b7] averages, not scored as wrong.\n'
