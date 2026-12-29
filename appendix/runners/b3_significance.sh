#!/usr/bin/env bash
# =============================================================================
# Appendix item B3 — statistical significance for the reported deltas.
#
# Reviewer point answered: #1, #3 and #4 all complain that single-seed point
#   estimates are reported without any uncertainty, and #3 asks specifically
#   whether the 0.62 margin over PFD means anything. Two complementary tests,
#   because the deltas in the paper are of two different kinds:
#     1. analysis/copula_rank_mcnemar.py — paired exact McNemar over ROUTING
#        assignments, rank-0 vs rank-8. This is the right test for a routing
#        delta: every test example is routed by both variants, so the pairing is
#        exact and the discordant pairs are the only informative quantity.
#     2. analysis/bootstrap_ci.py — paired bootstrap CI over the AP deltas of
#        one or more routers against the same frozen expert bank. This is the
#        right test for an AP delta, where the per-example scores are bounded in
#        [0,1] and the tasks have very different sizes.
#   Neither is a substitute for a multi-seed study; both are conditional on the
#   one trained expert bank and on the frozen embeddings. Say so in the text.
#
# COST: 0-GPU. McNemar reads two .npz score caches. The bootstrap routes cached
#   test embeddings and looks up cached generations; nothing is decoded.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (checked by the preflight):
#   1. <baseline-score-cache>: rank-0 cache with keys "test::<task>", written by
#      entrypoints/run_copula_routing_pilot.py (see appendix item B2). Default
#      <stat-router-run>/asa_score_cache_<order>.npz.
#   2. <rank-score-cache>: rank-sweep cache with keys "r<rank>::test::<task>",
#      written by entrypoints/run_copula_rank_sweep.py --score-cache PATH.
#      That flag has no default, so the path here is a convention, not a
#      guarantee: pass --rank-score-cache with whatever path the sweep used.
#      NOTE the two caches have DIFFERENT key layouts and are not
#      interchangeable; rank 0 is only ever read from the baseline cache.
#   3. <run-dir>/outputs/pred_cache/<task>/expert_<idx>.jsonl — the frozen
#      generation cache the bootstrap scores against, plus the run's final-round
#      predictions.
#   4. <emb-dir>/<task>/test.npz for every task.
#   5. analysis/bootstrap_ci.py itself. It is being added by a parallel change;
#      if it is not on disk yet this runner refuses immediately instead of
#      running half the item.
#
# Usage examples:
#   bash appendix/runners/b3_significance.sh \
#       --router-dir outputs/logs_and_outputs/<run>/outputs/15-yahoo/saved_weights \
#       --label statistical_k5
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${PREFIX:=sigroute}"
: "${SEED:=42}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b3}"
: "${METRIC:=em}"
: "${N_BOOT:=2000}"
: "${TABLE_RANKS:=2,4,8}"
: "${MCNEMAR_A:=0}"
: "${MCNEMAR_B:=8}"

MCNEMAR="${REPO_ROOT}/analysis/copula_rank_mcnemar.py"
BOOTSTRAP="${REPO_ROOT}/analysis/bootstrap_ci.py"
RUN_DIR=""
EMB_DIR=""
STAT_ROUTER_RUN=""
BASELINE_CACHE=""
RANK_CACHE=""
ROUTER_DIRS=()
LABELS=()

usage() {
    sed -n '2,45p' "$0"
    cat <<USAGE

Usage: bash appendix/runners/b3_significance.sh [options]

  --order ORDER                default: ${ORDER}
  --run-dir DIR                completed run holding outputs/pred_cache; default
                               outputs/logs_and_outputs/${PREFIX}_t5l_<bench>_<tag>_s${SEED}
  --emb-dir DIR                <root>/<benchmark> with <task>/test.npz; default
                               derived from ${EMB_ROOT}
  --baseline-score-cache PATH  rank-0 cache ("test::<task>" keys)
  --rank-score-cache PATH      rank-sweep cache ("r<rank>::test::<task>" keys)
  --stat-router-run DIR        only used to derive the two cache defaults
  --router-dir DIR             repeatable; router checkpoints to bootstrap
                               (at least one required)
  --label LABEL                repeatable; one per --router-dir. If omitted the
                               labels are derived from the run directory names.
  --metric em|rougeL           per-example scorer (default: ${METRIC})
  --n-boot INT                 bootstrap resamples (default: ${N_BOOT})
  --seed INT                   bootstrap seed, also used to derive run names
                               (default: ${SEED})
  --table-ranks CSV            McNemar per-task error columns (default: ${TABLE_RANKS})
  --mcnemar-a INT              first rank of the paired test (default: ${MCNEMAR_A})
  --mcnemar-b INT              second rank of the paired test (default: ${MCNEMAR_B})
  --out-dir DIR                report directory (default: ${OUT_DIR})
  --prefix STR                 only used to derive run names (default: ${PREFIX})
  --python BIN                 python interpreter (default: ${PYTHON_BIN})
  -h, --help                   this text
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDER="$2"; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --baseline-score-cache) BASELINE_CACHE="$2"; shift 2 ;;
        --rank-score-cache) RANK_CACHE="$2"; shift 2 ;;
        --stat-router-run) STAT_ROUTER_RUN="$2"; shift 2 ;;
        --router-dir) ROUTER_DIRS+=("$2"); shift 2 ;;
        --label) LABELS+=("$2"); shift 2 ;;
        --metric) METRIC="$2"; shift 2 ;;
        --n-boot) N_BOOT="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --table-ranks) TABLE_RANKS="$2"; shift 2 ;;
        --mcnemar-a) MCNEMAR_A="$2"; shift 2 ;;
        --mcnemar-b) MCNEMAR_B="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --prefix) PREFIX="$2"; shift 2 ;;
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

if [[ -z "${RUN_DIR}" ]]; then
    RUN_DIR="${REPO_ROOT}/outputs/logs_and_outputs/${PREFIX}_t5l_${BENCH_TAG}_${ORDER_TAG}_s${SEED}"
fi
if [[ -z "${EMB_DIR}" ]]; then
    EMB_DIR="${EMB_ROOT}/${BENCHMARK}"
fi
if [[ -z "${STAT_ROUTER_RUN}" ]]; then
    STAT_ROUTER_RUN="${REPO_ROOT}/outputs/logs_and_outputs/${PREFIX}_router_statistical_k5_t5l_${BENCH_TAG}_${ORDER_TAG}_s${SEED}"
fi
if [[ -z "${BASELINE_CACHE}" ]]; then
    BASELINE_CACHE="${STAT_ROUTER_RUN}/asa_score_cache_${ORDER}.npz"
fi
if [[ -z "${RANK_CACHE}" ]]; then
    RANK_CACHE="${STAT_ROUTER_RUN}/copula_rank_sweep_cache_${ORDER}.npz"
fi

if [[ ${#ROUTER_DIRS[@]} -eq 0 ]]; then
    printf '[ERROR] no --router-dir given; the bootstrap has nothing to score.\n' >&2
    printf '        Pass one or more final-round checkpoints, e.g.\n' >&2
    printf '          --router-dir %s/outputs/15-<last_task>/saved_weights --label full\n' "${RUN_DIR}" >&2
    exit 2
fi
if [[ ${#LABELS[@]} -eq 0 ]]; then
    # A checkpoint lives at <run>/outputs/<r>-<task>/saved_weights, so the run
    # name is three levels up. Only use it when the path really has that shape;
    # otherwise fall back to the directory's own name rather than inventing a
    # label out of an unrelated path component.
    for router in "${ROUTER_DIRS[@]}"; do
        router_parent="$(dirname "${router}")"
        if [[ "$(basename "$(dirname "${router_parent}")")" == "outputs" ]]; then
            LABELS+=("$(basename "$(dirname "$(dirname "${router_parent}")")")")
        else
            LABELS+=("$(basename "${router}")")
        fi
    done
    printf '[b3] no --label given; derived labels: %s\n' "${LABELS[*]}"
    printf '[b3] pass --label once per --router-dir if these are not the names you want\n'
    printf '     in the appendix table.\n'
fi
if [[ ${#LABELS[@]} -ne ${#ROUTER_DIRS[@]} ]]; then
    printf '[ERROR] %d --label for %d --router-dir; they must pair up one to one.\n' \
        "${#LABELS[@]}" "${#ROUTER_DIRS[@]}" >&2
    exit 2
fi

# ── preflight: name every missing path before doing any work ─────────────────
if [[ ! -f "${MCNEMAR}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${MCNEMAR}" >&2
    exit 2
fi
if [[ ! -f "${BOOTSTRAP}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${BOOTSTRAP}" >&2
    printf '        analysis/bootstrap_ci.py is added by a parallel change to this branch.\n' >&2
    printf '        Rebase or fetch that change before running appendix item B3; running\n' >&2
    printf '        only the McNemar half would leave the AP deltas without a CI.\n' >&2
    exit 2
fi
for cache in "${BASELINE_CACHE}" "${RANK_CACHE}"; do
    if [[ ! -f "${cache}" ]]; then
        printf '[ERROR] missing score cache: %s\n' "${cache}" >&2
        printf '        Build the rank-0 cache with appendix item B2 (it runs the copula\n' >&2
        printf '        pilot), and the rank-sweep cache with\n' >&2
        printf '          python entrypoints/run_copula_rank_sweep.py --order %s \\\n' "${ORDER}" >&2
        printf '              --stat-router-run %s \\\n' "${STAT_ROUTER_RUN}" >&2
        printf '              --emb-dir %s --score-cache %s --output <json>\n' "${EMB_DIR}" "${RANK_CACHE}" >&2
        exit 2
    fi
done
if [[ ! -d "${RUN_DIR}/outputs/pred_cache" ]]; then
    printf '[ERROR] missing generation cache: %s\n' "${RUN_DIR}/outputs/pred_cache" >&2
    printf '        The AP bootstrap is a lookup over cached generations; without the\n' >&2
    printf '        pred_cache there is nothing to resample. Copy it from the GPU machine.\n' >&2
    exit 2
fi
if [[ ! -d "${EMB_DIR}" ]]; then
    printf '[ERROR] missing embedding directory: %s\n' "${EMB_DIR}" >&2
    exit 2
fi
for router in "${ROUTER_DIRS[@]}"; do
    if [[ ! -f "${router}/tbdpen_stats.npz" ]]; then
        printf '[ERROR] not a router checkpoint (no tbdpen_stats.npz): %s\n' "${router}" >&2
        exit 2
    fi
done

TASKS=()
while IFS= read -r task; do
    TASKS+=("${task}")
done < <("${PYTHON_BIN}" -c 'import sys; sys.path.insert(0, sys.argv[1]); from src.sigroute.ablation.config import ORDERS, normalize_order; print("\n".join(ORDERS[normalize_order(sys.argv[2])]))' "${REPO_ROOT}" "${ORDER}")
if [[ ${#TASKS[@]} -eq 0 ]]; then
    printf '[ERROR] could not resolve the task list for %s\n' "${ORDER}" >&2
    exit 2
fi
for task in "${TASKS[@]}"; do
    emb="${EMB_DIR}/${task}/test.npz"
    if [[ ! -f "${emb}" ]]; then
        printf '[ERROR] missing test embedding: %s\n' "${emb}" >&2
        exit 2
    fi
    if [[ ! -d "${RUN_DIR}/outputs/pred_cache/${task}" ]]; then
        printf '[ERROR] missing generation cache for task %s: %s\n' \
            "${task}" "${RUN_DIR}/outputs/pred_cache/${task}" >&2
        exit 2
    fi
done
printf '[b3] preflight OK: order=%s tasks=%d routers=%d\n' "${ORDER}" "${#TASKS[@]}" "${#ROUTER_DIRS[@]}"

mkdir -p "${OUT_DIR}"

# sklearn k-means is reachable through the router load path; on macOS these two
# are not optional (see README section 2).
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

# ── 1. paired McNemar over routing assignments ───────────────────────────────
MCNEMAR_JSON="${OUT_DIR}/mcnemar_${ORDER}_r${MCNEMAR_A}_vs_r${MCNEMAR_B}.json"
printf '\n[b3] $ %s %s --order %s --baseline-score-cache %s --rank-score-cache %s --table-ranks %s --mcnemar-a %s --mcnemar-b %s --split test --output %s\n' \
    "${PYTHON_BIN}" "${MCNEMAR}" "${ORDER}" "${BASELINE_CACHE}" "${RANK_CACHE}" \
    "${TABLE_RANKS}" "${MCNEMAR_A}" "${MCNEMAR_B}" "${MCNEMAR_JSON}"
"${PYTHON_BIN}" "${MCNEMAR}" \
    --order "${ORDER}" \
    --baseline-score-cache "${BASELINE_CACHE}" \
    --rank-score-cache "${RANK_CACHE}" \
    --table-ranks "${TABLE_RANKS}" \
    --mcnemar-a "${MCNEMAR_A}" \
    --mcnemar-b "${MCNEMAR_B}" \
    --split test \
    --output "${MCNEMAR_JSON}"

# ── 2. paired bootstrap CI over AP deltas ────────────────────────────────────
BOOTSTRAP_JSON="${OUT_DIR}/bootstrap_ci_${ORDER}_${METRIC}.json"
BOOTSTRAP_ARGS=(
    --run_dir "${RUN_DIR}"
    --order "${ORDER}"
    --emb_dir "${EMB_DIR}"
    --metric "${METRIC}"
    --n_boot "${N_BOOT}"
    --seed "${SEED}"
    --out "${BOOTSTRAP_JSON}"
)
for idx in "${!ROUTER_DIRS[@]}"; do
    BOOTSTRAP_ARGS+=(--router_dir "${ROUTER_DIRS[${idx}]}" --label "${LABELS[${idx}]}")
done
printf '\n[b3] $ %s %s %s\n' "${PYTHON_BIN}" "${BOOTSTRAP}" "${BOOTSTRAP_ARGS[*]}"
"${PYTHON_BIN}" "${BOOTSTRAP}" "${BOOTSTRAP_ARGS[@]}"

printf '\n[b3] DONE.\n'
printf '[b3]   McNemar   : %s\n' "${MCNEMAR_JSON}"
printf '[b3]   Bootstrap : %s\n' "${BOOTSTRAP_JSON}"
printf '[b3] Both are conditional on ONE expert bank and ONE seed. The appendix must\n'
printf '     say that explicitly; a paired test on a single run is not a seed study.\n'
