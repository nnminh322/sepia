#!/usr/bin/env bash
# =============================================================================
# Appendix item B2 — task confusion matrix and top confused pairs.
#
# Reviewer point answered: #1, #3 and #4 all ask WHICH tasks the router confuses,
#   not just how many errors remain. analysis/copula_routing.py produces the
#   paired error anatomy (statistical_k5 vs copula rank-8 vs copula-MP), the
#   per-task corrected/regressed counts, the owner-margin summary, and the
#   top-N (source -> predicted) confusion pairs that the appendix table needs.
#
# COST: 0-GPU. CPU scoring over frozen signatures and cached embeddings. The
#   cache build is the expensive half (15 x 15 task-by-candidate scoring passes
#   over dev and test); analysis/copula_routing.py itself is seconds.
#
# HOW THE TWO CACHES ARE PRODUCED — this is the part that is easy to get wrong.
#   copula_routing.py does not compute scores. It reads two .npz caches:
#     baseline cache  keys "test::<task>"                 (rank-0 / Statistical K=5)
#     copula cache    keys "copula_fixed_r8::test::<task>"
#                     and  "copula_mp::test::<task>"      (rank-8 and MP-selected)
#   Only entrypoints/run_copula_routing_pilot.py writes that second key layout.
#   entrypoints/run_copula_rank_sweep.py writes "r<rank>::<split>::<task>"
#   instead and is the input for item B3's McNemar table, NOT for this one.
#   Both caches default to <stat-router-run>/{asa,copula}_score_cache_<order>.npz,
#   which is where the pilot writes them, so this runner keeps that convention.
#   Every cache carries a provenance manifest keyed on the signature hashes and
#   the absolute embedding directory: reuse a cache from a different router or a
#   moved embedding tree and the pilot aborts instead of mixing them.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (checked by the preflight):
#   1. <stat-router-run>/outputs/<r>-<task_r>/saved_weights/tbdpen_stats.npz for
#      every round r. The pilot re-validates all 15 prefixes and refuses any
#      signature drift, so a final-round-only copy is not enough.
#      This must be a CLEAN Statistical K=5 score router (K=5, router_mode=score,
#      score_dist=student_t) -- by default the run built by the statistical_k5
#      router control, not the headline copula run.
#   2. <emb-dir>/<task>/{train,dev,test}.npz for every task. train.npz is needed
#      because the copula factors are refit from the exact rows that produced
#      each component; dev.npz feeds the held-out NLL. On this machine only
#      train.npz exists, so dev/test have to come from the GPU machine.
#   No pred_cache is needed: B2 is routing-only.
#
# Usage examples:
#   bash appendix/runners/b2_confusion_matrix.sh
#   bash appendix/runners/b2_confusion_matrix.sh --order long_order3 --rebuild-cache
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${PREFIX:=sigroute}"
: "${SEED:=42}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b2}"
: "${TOP_CONFUSIONS:=15}"
: "${DEVICE:=cpu}"
: "${REBUILD_CACHE:=0}"

PILOT="${REPO_ROOT}/entrypoints/run_copula_routing_pilot.py"
ANATOMY="${REPO_ROOT}/analysis/copula_routing.py"
STAT_ROUTER_RUN=""
EMB_DIR=""
BASELINE_CACHE=""
COPULA_CACHE=""

usage() {
    sed -n '2,45p' "$0"
    cat <<USAGE

Usage: bash appendix/runners/b2_confusion_matrix.sh [options]

  --order ORDER               default: ${ORDER}
  --stat-router-run DIR       clean Statistical K=5 run holding per-round
                              saved_weights; default is derived as
                              outputs/logs_and_outputs/${PREFIX}_router_statistical_k5_t5l_<bench>_<tag>_s${SEED}
  --emb-dir DIR               <root>/<benchmark> with <task>/<split>.npz;
                              default derived from ${EMB_ROOT}
  --out-dir DIR               report directory (default: ${OUT_DIR})
  --top-confusions INT        confusion pairs to report (default: ${TOP_CONFUSIONS})
  --rebuild-cache             rebuild both score caches even if they exist
  --baseline-score-cache PATH override the rank-0 cache path
  --copula-score-cache PATH   override the rank-8 / MP cache path
  --device DEV                torch device for the baseline scorer (default: ${DEVICE})
  --seed INT                  only used to derive the run name (default: ${SEED})
  --prefix STR                only used to derive the run name (default: ${PREFIX})
  --python BIN                python interpreter (default: ${PYTHON_BIN})
  -h, --help                  this text
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDER="$2"; shift 2 ;;
        --stat-router-run) STAT_ROUTER_RUN="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --top-confusions) TOP_CONFUSIONS="$2"; shift 2 ;;
        --rebuild-cache) REBUILD_CACHE=1; shift ;;
        --baseline-score-cache) BASELINE_CACHE="$2"; shift 2 ;;
        --copula-score-cache) COPULA_CACHE="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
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

if [[ -z "${STAT_ROUTER_RUN}" ]]; then
    STAT_ROUTER_RUN="${REPO_ROOT}/outputs/logs_and_outputs/${PREFIX}_router_statistical_k5_t5l_${BENCH_TAG}_${ORDER_TAG}_s${SEED}"
fi
if [[ -z "${EMB_DIR}" ]]; then
    EMB_DIR="${EMB_ROOT}/${BENCHMARK}"
fi
if [[ -z "${BASELINE_CACHE}" ]]; then
    BASELINE_CACHE="${STAT_ROUTER_RUN}/asa_score_cache_${ORDER}.npz"
fi
if [[ -z "${COPULA_CACHE}" ]]; then
    COPULA_CACHE="${STAT_ROUTER_RUN}/copula_score_cache_${ORDER}.npz"
fi

# ── preflight: name every missing path before doing any work ─────────────────
for required in "${PILOT}" "${ANATOMY}"; do
    if [[ ! -f "${required}" ]]; then
        printf '[ERROR] missing script: %s\n' "${required}" >&2
        exit 2
    fi
done
if [[ ! -d "${STAT_ROUTER_RUN}" ]]; then
    printf '[ERROR] missing Statistical K=5 router run: %s\n' "${STAT_ROUTER_RUN}" >&2
    printf '        Copy it from the GPU machine, or pass --stat-router-run. It must be a\n' >&2
    printf '        clean score router (K=5, router_mode=score); the headline run uses the\n' >&2
    printf '        copula mode and the pilot will reject it.\n' >&2
    exit 2
fi
if [[ ! -d "${EMB_DIR}" ]]; then
    printf '[ERROR] missing embedding directory: %s\n' "${EMB_DIR}" >&2
    exit 2
fi

TASKS=()
while IFS= read -r task; do
    TASKS+=("${task}")
done < <("${PYTHON_BIN}" -c 'import sys; sys.path.insert(0, sys.argv[1]); from src.sigroute.ablation.config import ORDERS, normalize_order; print("\n".join(ORDERS[normalize_order(sys.argv[2])]))' "${REPO_ROOT}" "${ORDER}")
if [[ ${#TASKS[@]} -eq 0 ]]; then
    printf '[ERROR] could not resolve the task list for %s\n' "${ORDER}" >&2
    exit 2
fi

ROUND=0
for task in "${TASKS[@]}"; do
    ROUND=$((ROUND + 1))
    stats="${STAT_ROUTER_RUN}/outputs/${ROUND}-${task}/saved_weights/tbdpen_stats.npz"
    if [[ ! -f "${stats}" ]]; then
        printf '[ERROR] missing round-%d router checkpoint: %s\n' "${ROUND}" "${stats}" >&2
        printf '        run_copula_routing_pilot.py re-validates every causal prefix.\n' >&2
        exit 2
    fi
    for split in train dev test; do
        emb="${EMB_DIR}/${task}/${split}.npz"
        if [[ ! -f "${emb}" ]]; then
            printf '[ERROR] missing %s embedding: %s\n' "${split}" "${emb}" >&2
            printf '        B2 needs all three splits: train to refit the copula factors on the\n' >&2
            printf '        exact rows behind each component, dev for the held-out NLL, test for\n' >&2
            printf '        the confusion counts.\n' >&2
            exit 2
        fi
    done
done
printf '[b2] preflight OK: order=%s tasks=%d router=%s\n' "${ORDER}" "${#TASKS[@]}" "${STAT_ROUTER_RUN}"

mkdir -p "${OUT_DIR}"

# sklearn k-means sits under the signature partition; on macOS these two are not
# optional (see README section 2).
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

# ── build the two score caches when missing (or when asked) ──────────────────
NEED_BUILD=0
if [[ "${REBUILD_CACHE}" == "1" ]]; then
    NEED_BUILD=1
    printf '[b2] --rebuild-cache: both score caches will be recomputed.\n'
fi
if [[ ! -f "${BASELINE_CACHE}" ]]; then
    NEED_BUILD=1
    printf '[b2] baseline score cache absent: %s\n' "${BASELINE_CACHE}"
fi
if [[ ! -f "${COPULA_CACHE}" ]]; then
    NEED_BUILD=1
    printf '[b2] copula score cache absent: %s\n' "${COPULA_CACHE}"
fi

if [[ "${NEED_BUILD}" == "1" ]]; then
    PILOT_ARGS=(
        --order "${ORDER}"
        --stat-router-run "${STAT_ROUTER_RUN}"
        --emb-dir "${EMB_DIR}"
        --variants all
        --device "${DEVICE}"
        --baseline-score-cache "${BASELINE_CACHE}"
        --copula-score-cache "${COPULA_CACHE}"
        --output "${OUT_DIR}/copula_pilot_${ORDER}.json"
    )
    if [[ "${REBUILD_CACHE}" == "1" ]]; then
        PILOT_ARGS+=(--rebuild-baseline-score-cache --rebuild-copula-score-cache)
    fi
    printf '\n[b2] $ %s %s %s\n' "${PYTHON_BIN}" "${PILOT}" "${PILOT_ARGS[*]}"
    "${PYTHON_BIN}" "${PILOT}" "${PILOT_ARGS[@]}"
    for produced in "${BASELINE_CACHE}" "${COPULA_CACHE}"; do
        if [[ ! -f "${produced}" ]]; then
            printf '[ERROR] the pilot did not produce the expected cache: %s\n' "${produced}" >&2
            exit 2
        fi
    done
else
    printf '[b2] both score caches already present; reusing them.\n'
    printf '[b2]   baseline=%s\n' "${BASELINE_CACHE}"
    printf '[b2]   copula  =%s\n' "${COPULA_CACHE}"
fi

# ── the confusion anatomy itself ─────────────────────────────────────────────
OUT_JSON="${OUT_DIR}/confusions_${ORDER}.json"
printf '\n[b2] $ %s %s --order %s --baseline-score-cache %s --copula-score-cache %s --top-confusions %s --output %s\n' \
    "${PYTHON_BIN}" "${ANATOMY}" "${ORDER}" "${BASELINE_CACHE}" "${COPULA_CACHE}" \
    "${TOP_CONFUSIONS}" "${OUT_JSON}"
"${PYTHON_BIN}" "${ANATOMY}" \
    --order "${ORDER}" \
    --baseline-score-cache "${BASELINE_CACHE}" \
    --copula-score-cache "${COPULA_CACHE}" \
    --top-confusions "${TOP_CONFUSIONS}" \
    --output "${OUT_JSON}"

printf '\n[b2] DONE. Report: %s\n' "${OUT_JSON}"
printf '[b2] The appendix table uses top_confusions["copula_fixed_r8"], i.e. the pairs\n'
printf '     that survive the dependence correction -- not the rank-0 pairs.\n'
