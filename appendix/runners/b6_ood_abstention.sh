#!/usr/bin/env bash
# =============================================================================
# Appendix item B6 -- OOD probe / abstention with a task the bank never saw.
#
# Reviewer point : #2 ("is the frozen representation adequate?" and "how well
#                  calibrated are scores estimated sequentially on different
#                  distributions?"), #3 (inter- vs intra-task separation in the
#                  frozen space), #4 (the router always selects one of the tasks
#                  it has already seen and cannot refuse an input).
#                  The paper concedes the no-OOD-detection limitation and stops
#                  there. This item measures that the router already CARRIES the
#                  signal to abstain, without changing the method: threshold the
#                  tilt-corrected score S^(r) and read off the trade-off between
#                  ID abstention, OOD detection, and the routing accuracy that
#                  survives on the non-abstained ID examples, plus the AUROC of
#                  -S^(r) as an OOD detector.
#
# Cost           : 0-GPU / T1. Loads a stored signature bank and scores cached
#                  embeddings on CPU. No generation, no training, no backbone
#                  forward pass, no pred_cache lookup.
#
# Required artifacts (checked by the preflight below, BEFORE any work):
#   1. Held-out embeddings for EVERY task of --order:
#        <emb_dir>/<task>/test.npz
#      WARNING, current machine: data/embeddings_t5/t5-large/Long_Sequence holds
#      train.npz ONLY for its 15 tasks -- there is no test.npz anywhere in this
#      tree. src/sigroute/ablation/ood_abstention.py accepts --split test and
#      nothing else (a train fallback would turn a held-out probe into an
#      in-sample diagnostic while keeping the "test" label, which the loader
#      refuses on purpose). So B6 CANNOT run here until test.npz is copied from
#      the GPU machine.
#   2. One LEAVE-ONE-OUT router per held-out task. This is the part that is easy
#      to get wrong: ood_abstention.py calls load_router(router_dir, d, id_tasks)
#      with id_tasks = order minus the held-out task, and load_router aborts
#      unless the stored signature order equals that list exactly. The final
#      15-task checkpoint of an ordinary run is therefore NOT usable -- it knows
#      the held-out task, so nothing about it is out of distribution. Each probe
#      needs a router built over the reduced order (router_build.py with the
#      held-out task removed), i.e. a 14-signature bank.
#      Pass --router-dir with a literal {task} placeholder, e.g.
#        --router-dir outputs/logs_and_outputs/loo_{task}_long_order4/outputs/14-yahoo/saved_weights
#      The placeholder is substituted with each held-out task name. A path
#      without the placeholder is accepted only when exactly one
#      --held-out-task is requested.
#
# Writes         : <out-dir>/ood_<order>_heldout_<task>.json (one per probe)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT
cd "${REPO_ROOT}"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${SPLIT:=test}"
: "${SCORE_TYPE:=final_logit}"
: "${N_THRESHOLDS:=51}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5/t5-large}"
: "${EMB_DIR:=}"
: "${ROUTER_DIR:=}"
: "${OUT_DIR:=}"

HELD_OUT_TASKS=()

usage() {
    cat <<'USAGE'
Usage: bash appendix/runners/b6_ood_abstention.sh --router-dir DIR [options]

  --router-dir DIR       leave-one-out router checkpoint holding tbdpen_stats.npz.
                         Use a literal {task} placeholder to point at one router
                         per held-out task; a plain path is allowed only with a
                         single --held-out-task.  REQUIRED.
  --emb-dir DIR          <root>/<benchmark> holding <task>/<split>.npz
                         (default: data/embeddings_t5/t5-large/<benchmark of --order>)
  --order ORDER          long_order3 | long_order4 | superni_order1 | superni_order2
                         (default: long_order4)
  --held-out-task TASK   repeatable; the OOD probe task, excluded from the router.
                         Default: three tasks chosen for the given order (see the
                         script header of the defaults block).
  --split SPLIT          test (the only split ood_abstention.py accepts)
  --score-type TYPE      final_logit (the only score implemented)
  --n-thresholds INT     grid points swept over the pooled S^(r) range (default 51)
  --out-dir DIR          default: outputs/appendix/b6
  --help                 this message
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --router-dir) ROUTER_DIR="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --order) ORDER="$2"; shift 2 ;;
        --held-out-task) HELD_OUT_TASKS+=("$2"); shift 2 ;;
        --split) SPLIT="$2"; shift 2 ;;
        --score-type) SCORE_TYPE="$2"; shift 2 ;;
        --n-thresholds) N_THRESHOLDS="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

# sklearn k-means is reached through the router loader on some presets; the
# README states these two are not optional on macOS (segfault without them).
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

# Order name and task list come from the single source of truth
# (src/sigroute/ablation/config.py), never from a copy pasted into bash.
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

case "${ORDER}" in
    long_order*) BENCHMARK="Long_Sequence" ;;
    superni_order*) BENCHMARK="SuperNI" ;;
    *) printf '[ERROR] cannot map order %s to a benchmark directory\n' "${ORDER}" >&2; exit 2 ;;
esac
: "${EMB_DIR:=${EMB_ROOT}/${BENCHMARK}}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/b6}"

# Default probes: three tasks that span the difficulty range of the OOD question
# rather than three arbitrary names.  Long Sequence: yelp (its near-duplicate
# sibling amazon STAYS in the bank, so the detector has to separate an unseen
# task from an almost identical seen one -- the hard case), dbpedia (topic
# classification, no close sibling -- the easy case), multirc (the task the
# appendix already reports as the routing collapse, 1322/1464).  SuperNI:
# task363 (sentiment, siblings task1687/task875 stay), task1290 (summarization,
# sibling task511 stays), task1510 (relation extraction, distinctive).
if [[ ${#HELD_OUT_TASKS[@]} -eq 0 ]]; then
    if [[ "${BENCHMARK}" == "Long_Sequence" ]]; then
        HELD_OUT_TASKS=(yelp dbpedia multirc)
    else
        HELD_OUT_TASKS=(
            task363_sst2_polarity_classification
            task1290_xsum_summarization
            task1510_evalution_relation_extraction
        )
    fi
    printf '[b6] no --held-out-task given; using the default probe set for %s: %s\n' \
        "${ORDER}" "${HELD_OUT_TASKS[*]}"
fi

# ---- preflight: refuse now, not three minutes in --------------------------
if [[ "${SPLIT}" != "test" ]]; then
    printf '[ERROR] --split must be test; ood_abstention.py implements no other split\n' >&2
    exit 2
fi
if [[ "${SCORE_TYPE}" != "final_logit" ]]; then
    printf '[ERROR] --score-type must be final_logit; no other score is implemented\n' >&2
    exit 2
fi
if [[ -z "${ROUTER_DIR}" ]]; then
    printf '[ERROR] --router-dir is required.\n' >&2
    printf '[ERROR] There is no default: a B6 probe needs a LEAVE-ONE-OUT router\n' >&2
    printf '[ERROR] (order minus the held-out task), and no such checkpoint has a\n' >&2
    printf '[ERROR] conventional location in this tree.  Guessing one would be the\n' >&2
    printf '[ERROR] silent fallback the README calls the top hazard.\n' >&2
    exit 2
fi
if [[ "${ROUTER_DIR}" != *"{task}"* && ${#HELD_OUT_TASKS[@]} -gt 1 ]]; then
    printf '[ERROR] --router-dir has no {task} placeholder but %d held-out tasks were requested.\n' \
        "${#HELD_OUT_TASKS[@]}" >&2
    printf '[ERROR] One router cannot serve several probes: each probe needs the bank\n' >&2
    printf '[ERROR] fitted WITHOUT its own held-out task.\n' >&2
    exit 2
fi

SCRIPT_PY="${REPO_ROOT}/src/sigroute/ablation/ood_abstention.py"
if [[ ! -f "${SCRIPT_PY}" ]]; then
    printf '[ERROR] missing analysis script: %s\n' "${SCRIPT_PY}" >&2
    exit 2
fi
if [[ ! -d "${EMB_DIR}" ]]; then
    printf '[ERROR] missing embedding directory: %s\n' "${EMB_DIR}" >&2
    exit 2
fi
for task in "${TASKS[@]}"; do
    if [[ ! -f "${EMB_DIR}/${task}/${SPLIT}.npz" ]]; then
        printf '[ERROR] missing embeddings: %s\n' "${EMB_DIR}/${task}/${SPLIT}.npz" >&2
        printf '[ERROR] Every task of %s must be present: the probe scores all 14 ID\n' "${ORDER}" >&2
        printf '[ERROR] tasks plus the held-out one.  Copy the %s split from the GPU machine.\n' "${SPLIT}" >&2
        exit 2
    fi
done
for task in "${HELD_OUT_TASKS[@]}"; do
    found=0
    for known in "${TASKS[@]}"; do
        if [[ "${task}" == "${known}" ]]; then
            found=1
            break
        fi
    done
    if [[ "${found}" -ne 1 ]]; then
        printf '[ERROR] --held-out-task %s is not part of order %s\n' "${task}" "${ORDER}" >&2
        exit 2
    fi
    probe_router="${ROUTER_DIR//\{task\}/${task}}"
    if [[ ! -f "${probe_router}/tbdpen_stats.npz" ]]; then
        printf '[ERROR] missing leave-one-out router for held-out task %s:\n' "${task}" >&2
        printf '[ERROR]   %s/tbdpen_stats.npz\n' "${probe_router}" >&2
        printf '[ERROR] Build it with src/sigroute/ablation/router_build.py over the order\n' >&2
        printf '[ERROR] with %s removed, or copy it from the GPU machine.\n' "${task}" >&2
        exit 2
    fi
done

mkdir -p "${OUT_DIR}"

run_py() {
    printf '[cmd] OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE'
    printf ' %q' "$@"
    printf '\n'
    "$@"
}

printf '[b6] order=%s  benchmark=%s  split=%s  probes=%d\n' \
    "${ORDER}" "${BENCHMARK}" "${SPLIT}" "${#HELD_OUT_TASKS[@]}"
printf '[b6] emb_dir=%s\n' "${EMB_DIR}"
printf '[b6] out_dir=%s\n' "${OUT_DIR}"

for task in "${HELD_OUT_TASKS[@]}"; do
    probe_router="${ROUTER_DIR//\{task\}/${task}}"
    out_json="${OUT_DIR}/ood_${ORDER}_heldout_${task}.json"
    printf '\n[b6] ---- held-out task: %s ----\n' "${task}"
    run_py "${PYTHON_BIN}" -m src.sigroute.ablation.ood_abstention \
        --router_dir "${probe_router}" \
        --emb_dir "${EMB_DIR}" \
        --order "${ORDER}" \
        --held_out_task "${task}" \
        --split "${SPLIT}" \
        --score_type "${SCORE_TYPE}" \
        --n_thresholds "${N_THRESHOLDS}" \
        --out "${out_json}"
    printf '[b6] wrote %s\n' "${out_json}"
done

printf '\n[b6] done: %d probe(s) under %s\n' "${#HELD_OUT_TASKS[@]}" "${OUT_DIR}"
