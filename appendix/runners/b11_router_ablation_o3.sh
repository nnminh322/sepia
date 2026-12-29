#!/usr/bin/env bash
# =============================================================================
# Appendix item B11 -- fill the order gap in the router-comparison table.
#
# Reviewer point : none of the four reviews caught this, which is exactly why it
#                  is worth closing before they do.  The paper's router-comparison
#                  table reports AP and FT for long_order4 only, while its error
#                  counts are presented as order-invariant.  Every neighbouring
#                  table (cross-ablation, expert-ablation) carries both long
#                  orders.  A reader who notices the asymmetry has to guess
#                  whether O3 was run and dropped.
#
# THE INVARIANCE ARGUMENT, STATED EXPLICITLY (this is the whole justification
# for the shape of this runner, and the appendix text must carry it too):
#   The final signature bank is the same SET of per-task signatures no matter
#   what order the tasks arrived in.  Each signature is fit from that task's own
#   embeddings through a frozen backbone, with a fixed k-means seed, and the
#   copula factor is estimated from the same data; no state flows between tasks.
#   So the final bank -- and therefore every final routing decision, and therefore
#   the ERROR COUNTS -- is identical for O3 and O4 BY CONSTRUCTION.  Running one
#   order for the Err column is legitimate, not a shortcut.
#   AP and FT are a different matter.  They are not properties of the router
#   alone: AP is read off the frozen EXPERT bank that the router indexes into,
#   and that bank depends on arrival order (the directed regulariser's teacher
#   for task t is chosen among tasks that arrived before t).  FT is a property of
#   the whole trajectory, which is order by definition.  Hence: Err once, AP/FT
#   per order.  That is what this runner produces for long_order3.
#   CAVEAT, do not lose it: the invariance holds for the copula/score-only router
#   of the paper.  Router variants that fit residual parameters on a prefix
#   (router_mode full / residual / tilt in router_build.py) are NOT order
#   invariant, and their Err column must be rerun per order as well.
#
# Cost           : 0-GPU / T1.  predict_ap.py replays routing decisions over
#                  cached test embeddings and reads the routed expert's cached
#                  generation.  Nothing is generated and no expert is loaded, so
#                  the expert bank is held fixed by construction: every variant
#                  is scored against the SAME pred_cache, which is what makes the
#                  AP differences attributable to routing alone.
#
# Required artifacts (checked by the preflight, BEFORE any work):
#   1. The completed long_order3 run holding the frozen expert bank:
#        <run-dir>/outputs/pred_cache/<task>/expert_<idx>.jsonl
#        <run-dir>/outputs/<T>-<last task>/predict_predictions.jsonl
#      (run sigroute_t5l_long_order3_s42 is the one whose parity was verified at
#      81.65 predicted vs 81.63 published.)
#   2. Per --router-dir: the FINAL checkpoint (<dir>/tbdpen_stats.npz) AND the
#      per-round checkpoints of the run it belongs to
#        <router run>/outputs/<r>-<task_r>/saved_weights/tbdpen_stats.npz
#      for r = 1..T.  The final checkpoint alone yields AP; FT needs the full
#      continual matrix, which needs every round.  The runner derives the router
#      run root from the final checkpoint path (three levels up) and refuses if
#      round 1 is absent -- reporting AP without FT here would silently answer
#      half the question the table asks.
#   3. Held-out embeddings <emb-dir>/<task>/test.npz for every task.
#   None of this is on the current machine: outputs/ has no pred_cache and no
#   checkpoint, and the local Long_Sequence embedding cache holds train.npz only.
#
# Writes         : <out-dir>/router_ablation_<order>_<label>.json (one per variant)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT
cd "${REPO_ROOT}"

: "${PYTHON_BIN:=python}"
# long_order3 is the point of the item; overridable by environment for a rerun
# of the O4 half against the same code path, never by a CLI flag.
: "${ORDER:=long_order3}"
: "${METRIC:=em}"
: "${SPLIT:=test}"
: "${RUN_ROOT:=${REPO_ROOT}/outputs/logs_and_outputs}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${RUN_DIR:=}"
: "${EMB_DIR:=}"
: "${OUT_DIR:=}"

ROUTER_DIRS=()
LABELS=()

usage() {
    cat <<'USAGE'
Usage: bash appendix/runners/b11_router_ablation_o3.sh --router-dir DIR [--router-dir DIR ...] [options]

  --run-dir DIR      completed run holding the frozen expert bank
                     (outputs/pred_cache + final predict_predictions.jsonl)
                     (default: outputs/logs_and_outputs/sigroute_t5l_<order>_s42)
  --emb-dir DIR      <root>/<benchmark> holding <task>/test.npz
                     (default: data/embeddings_t5/t5-large/Long_Sequence)
  --router-dir DIR   repeatable; FINAL checkpoint of one router variant, i.e.
                     <router run>/outputs/<T>-<last task>/saved_weights.
                     REQUIRED, at least one.
  --label LABEL      repeatable; one per --router-dir, used in the report file
                     name.  Omit them all to derive labels from the router run
                     directory names (the derivation is echoed).
  --metric METRIC    em (default) | rougeL
  --out-dir DIR      default: outputs/appendix/b11
  --help             this message

  ORDER=<order> in the environment overrides the fixed long_order3 target.
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --router-dir) ROUTER_DIRS+=("$2"); shift 2 ;;
        --label) LABELS+=("$2"); shift 2 ;;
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
    printf '[ERROR] ORDER=%s is not a known order (see src/sigroute/ablation/config.py ORDERS)\n' \
        "${ORDER}" >&2
    exit 2
fi
ORDER="${ORDER_INFO%%$'\n'*}"
TASKS_STR="${ORDER_INFO#*$'\n'}"
read -r -a TASKS <<< "${TASKS_STR}"
N_TASKS=${#TASKS[@]}
FIRST_TASK="${TASKS[0]}"
LAST_TASK="${TASKS[$((N_TASKS - 1))]}"

case "${ORDER}" in
    long_order*) BENCHMARK="Long_Sequence" ;;
    superni_order*) BENCHMARK="SuperNI" ;;
    *) printf '[ERROR] cannot map order %s to a benchmark directory\n' "${ORDER}" >&2; exit 2 ;;
esac

: "${RUN_DIR:=${RUN_ROOT}/sigroute_t5l_${ORDER}_s42}"
: "${EMB_DIR:=${EMB_ROOT}/${BENCHMARK}}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b11}"

case "${METRIC}" in
    em|rougeL) ;;
    *) printf '[ERROR] --metric must be em or rougeL, got: %s\n' "${METRIC}" >&2; exit 2 ;;
esac

if [[ ${#ROUTER_DIRS[@]} -eq 0 ]]; then
    printf '[ERROR] at least one --router-dir is required.\n' >&2
    printf '[ERROR] There is no default set: the row list of the router-comparison table\n' >&2
    printf '[ERROR] is a choice about what the appendix claims, not something to guess.\n' >&2
    usage >&2
    exit 2
fi
if [[ ${#LABELS[@]} -gt 0 && ${#LABELS[@]} -ne ${#ROUTER_DIRS[@]} ]]; then
    printf '[ERROR] %d --label given for %d --router-dir; pass one label per router or none.\n' \
        "${#LABELS[@]}" "${#ROUTER_DIRS[@]}" >&2
    exit 2
fi

# ---- preflight: shared expert bank ----------------------------------------
PREDICT_AP_PY="${REPO_ROOT}/src/sigroute/ablation/predict_ap.py"
if [[ ! -f "${PREDICT_AP_PY}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${PREDICT_AP_PY}" >&2
    exit 2
fi
if [[ ! -d "${RUN_DIR}" ]]; then
    printf '[ERROR] missing run dir: %s\n' "${RUN_DIR}" >&2
    exit 2
fi
if [[ ! -d "${RUN_DIR}/outputs/pred_cache" ]]; then
    printf '[ERROR] missing generation cache: %s/outputs/pred_cache\n' "${RUN_DIR}" >&2
    printf '[ERROR] Every variant must be scored against the SAME frozen bank; without the\n' >&2
    printf '[ERROR] cache there is no bank to hold fixed.  Copy it from the GPU machine.\n' >&2
    exit 2
fi
FINAL_PRED="${RUN_DIR}/outputs/${N_TASKS}-${LAST_TASK}/predict_predictions.jsonl"
if [[ ! -f "${FINAL_PRED}" ]]; then
    printf '[ERROR] missing final-round predictions: %s\n' "${FINAL_PRED}" >&2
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

# ---- preflight: one router variant per row --------------------------------
ROUTER_RUNS=()
RESOLVED_LABELS=()
for i in "${!ROUTER_DIRS[@]}"; do
    router_dir="${ROUTER_DIRS[${i}]}"
    if [[ ! -f "${router_dir}/tbdpen_stats.npz" ]]; then
        printf '[ERROR] missing router checkpoint: %s/tbdpen_stats.npz\n' "${router_dir}" >&2
        printf '[ERROR] TBDPENRouter.load silently no-ops on a missing directory, so this\n' >&2
        printf '[ERROR] check exists to keep an empty router from becoming a table row.\n' >&2
        exit 2
    fi
    # <router run>/outputs/<r>-<task>/saved_weights -> <router run>
    router_run="$(cd "${router_dir}/../../.." && pwd)"
    round1="${router_run}/outputs/1-${FIRST_TASK}/saved_weights/tbdpen_stats.npz"
    if [[ ! -f "${round1}" ]]; then
        printf '[ERROR] missing round-1 router checkpoint for variant %s:\n' "${router_dir}" >&2
        printf '[ERROR]   %s\n' "${round1}" >&2
        printf '[ERROR] AP comes from the final checkpoint, but FT is a property of the whole\n' >&2
        printf '[ERROR] trajectory and needs every round r = 1..%d.  This item exists to report\n' "${N_TASKS}" >&2
        printf '[ERROR] AP AND FT, so a partial answer is refused rather than half-printed.\n' >&2
        exit 2
    fi
    ROUTER_RUNS+=("${router_run}")
    if [[ ${#LABELS[@]} -gt 0 ]]; then
        RESOLVED_LABELS+=("${LABELS[${i}]}")
    else
        RESOLVED_LABELS+=("$(basename "${router_run}")")
    fi
done

if [[ ${#LABELS[@]} -eq 0 ]]; then
    printf '[b11] no --label given; labels derived from the router run directories: %s\n' \
        "${RESOLVED_LABELS[*]}"
fi

mkdir -p "${OUT_DIR}"

run_py() {
    printf '[cmd] OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

printf '[b11] order=%s  tasks=%d  metric=%s  variants=%d\n' \
    "${ORDER}" "${N_TASKS}" "${METRIC}" "${#ROUTER_DIRS[@]}"
printf '[b11] fixed expert bank = %s\n' "${RUN_DIR}"
printf '[b11] emb_dir            = %s\n' "${EMB_DIR}"
printf '[b11] out_dir            = %s\n' "${OUT_DIR}"

for i in "${!ROUTER_DIRS[@]}"; do
    router_dir="${ROUTER_DIRS[${i}]}"
    router_run="${ROUTER_RUNS[${i}]}"
    label="${RESOLVED_LABELS[${i}]}"
    out_json="${OUT_DIR}/router_ablation_${ORDER}_${label}.json"
    printf '\n[b11] ---- variant: %s ----\n' "${label}"
    run_py "${PYTHON_BIN}" -m src.sigroute.ablation.predict_ap \
        --run_dir "${RUN_DIR}" \
        --order "${ORDER}" \
        --router_dir "${router_dir}" \
        --matrix_router_run "${router_run}" \
        --emb_dir "${EMB_DIR}" \
        --split "${SPLIT}" \
        --metric "${METRIC}" \
        --out "${out_json}"
    printf '[b11] wrote %s\n' "${out_json}"
done

printf '\n[b11] done: %d variant(s) under %s\n' "${#ROUTER_DIRS[@]}" "${OUT_DIR}"
printf '[b11] Table columns: AP = predicted_matrix.metrics_*.Cl, FT = ...Fgt.\n'
printf '[b11] Check uncovered_lookups_total in each report first: a nonzero count means\n'
printf '[b11] some routed (task, expert) pair was never cached, and the report then carries\n'
printf '[b11] both the floor (uncovered scored wrong) and the covered-only reading, plus the\n'
printf '[b11] hard bounds Cl_lower / Fgt_upper.  Quote a bound, never the optimistic half.\n'
