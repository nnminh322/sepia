#!/usr/bin/env bash
# =============================================================================
# Appendix item C3 — directional risk C_{u->t} on the misroutes that actually
# happen (appendix section "Inside the directed regularizer"; supports Eq. 1).
#
# REVIEWER POINTS ANSWERED
#   Reinforces the paper's Eq. 1 and answers the "is the directed term doing
#   anything causal, or is this a general effect?" objection (R2/R4 con #6, D9).
#
# WHAT IT MEASURES
#   For a FINISHED run, on exactly the held-out queries the FINAL router sends
#   to the wrong expert:
#       C_{u->t} = E[ NLL(f_t) - NLL(f_u) | true task u, routed to t ]
#   i.e. the conditional teacher-forced token-mean NLL penalty of being answered
#   by the expert that RECEIVED the query instead of the expert that owns it.
#   Two forwards per event, no generation, no training.
#
#   The cells are split by arrival order and that split is the whole point:
#     * LOWER triangle (u earlier than t): an OLD query captured by a NEWER
#       expert. That expert was still trainable when u's data was reachable, so
#       this is the only direction the directed-reclaim term can ever act on —
#       the reclaimable half.
#     * UPPER triangle (u later than t): the receiving expert was already FROZEN
#       when u arrived. Nothing in the method can have improved it for u, so this
#       half is a built-in placebo. If both triangles move together, the effect
#       is not DR; if only the lower triangle moves, the direction is evidence.
#   WHAT THIS DOES NOT COVER: one run's C-matrix is a description, not a
#   comparison. The causal reading needs the matched DR-off branch scored on the
#   IDENTICAL event list — rerun this with --events-from <dr-on out-dir>/events.json
#   (and --require-routing-invariance), exactly as scripts/run_gpu_dr_analysis.sh
#   does in its dr-off step. Also note "lower/upper" is defined by ARRIVAL ORDER,
#   not by semantic similarity: it is a placebo by construction (freezing), not
#   a matched-difficulty control.
#
# COST: GPU light. Stage 2 does 2 no-grad forwards per misroute event with the
#   full frozen expert bank loaded; there is no sampling and no training. With
#   --routing-only it is 0-GPU: only the router and the cached test embeddings
#   are touched, and it stops after writing events.json.
#
# REQUIRED ARTIFACTS
#   analysis/directional_risk.py                     — in this repo
#   Stage 1 (routing, always):
#     <emb-dir>/<task>/test.npz          for EVERY task in the order
#     <run-dir>/outputs/<T>-<last_task>/saved_weights/tbdpen_stats.npz
#   Stage 2 (NLL, unless --routing-only):
#     <run-dir>/outputs/<r>-<task>/saved_weights/lora_weights_A.pt + _B.pt
#                                        for EVERY round r = 1..T
#     --model T5-Large weights, --data-dir CL_Benchmark, --task-config-dir the
#     FINAL round's config dir (its test list is the cumulative one)
#
#   On the machine this file was written on, ONLY
#   data/embeddings_t5/t5-large/Long_Sequence exists and it holds train.npz
#   ONLY — no test.npz, and no run directory at all. Both have to come from the
#   GPU machine first (test embeddings via
#   src/sigroute/embeddings/extract_t5.py --splits test). This runner checks
#   every one of those paths before loading anything.
#
# EXAMPLE
#   bash appendix/runners/c3_directional_risk.sh \
#       --run-dir /data/gpu/logs_and_outputs/sigroute_t5l_long_order3_s42 \
#       --order long_order3 --model /path/to/t5-large --device cuda \
#       --dr-tau-g 0.8
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${RUN_DIR:=}"
: "${ORDER:=long_order3}"
: "${MODEL:=google-t5/t5-large}"
: "${DATA_DIR:=${REPO_ROOT}/data/CL_Benchmark}"
: "${TASK_CONFIG_DIR:=}"
: "${EMB_DIR:=}"
: "${DEVICE:=cuda}"
: "${BATCH_SIZE:=32}"
: "${LORA_R:=}"
: "${LORA_ALPHA:=32}"
: "${MAX_SOURCE_LENGTH:=512}"
: "${MAX_TARGET_LENGTH:=50}"
: "${DR_TAU_G:=}"
: "${ROUTING_ONLY:=0}"
: "${PROXY_DISTANCE:=0}"
: "${PROXY_COMPETITIVE_THRESHOLD:=0.5}"
: "${EVENTS_FROM:=}"
: "${REQUIRE_ROUTING_INVARIANCE:=0}"
: "${OUT_DIR:=}"

usage() {
    cat <<'EOF'
Usage: bash appendix/runners/c3_directional_risk.sh --run-dir DIR --order ORDER [options]

Required:
  --run-dir DIR        finished run: <...>/logs_and_outputs/<run_name>
  --order ORDER        long_order3|long_order4|superni_order1|superni_order2 (aliases accepted)

Options:
  --model PATH_OR_ID   T5-Large weights                (default: google-t5/t5-large)
  --data-dir DIR       CL_Benchmark root               (default: <repo>/data/CL_Benchmark)
  --task-config-dir DIR final round's task config dir  (default: <repo>/data/t5_configs/gen_script_<order>_t5_configs/<last task>)
  --emb-dir DIR        <root>/<benchmark> with <task>/test.npz
                                                       (default: <repo>/data/embeddings_t5/t5-large/<benchmark>)
  --device STR         cuda | cpu | mps                (default: cuda)
  --batch-size INT     NLL forward batch               (default: 32)
  --lora-r INT         expert bank rank                (default: 8 for Long, 4 for SuperNI)
  --lora-alpha INT                                     (default: 32)
  --max-source-length INT                              (default: 512)
  --max-target-length INT                              (default: 50)
  --dr-tau-g FLOAT     also reconstruct round-specific (u,t) DR eligibility
  --proxy-distance     compare competitive proxies to real misroutes (needs --dr-tau-g)
  --routing-only       stop after events.json: 0-GPU, no model is loaded
  --events-from PATH   score the misroute identities pinned in this events.json (or its dir)
  --require-routing-invariance
                       with --events-from, refuse unless the router reproduces every assignment
  --out-dir DIR        report directory
                       (default: <repo>/outputs/appendix/c3_directional_risk/<run name>)
  -h, --help           this message

Every option also reads an environment variable of the same name in upper snake
case (RUN_DIR, ORDER, DEVICE, ...); the command line wins.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --order) ORDER="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --task-config-dir) TASK_CONFIG_DIR="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --lora-r) LORA_R="$2"; shift 2 ;;
        --lora-alpha) LORA_ALPHA="$2"; shift 2 ;;
        --max-source-length) MAX_SOURCE_LENGTH="$2"; shift 2 ;;
        --max-target-length) MAX_TARGET_LENGTH="$2"; shift 2 ;;
        --dr-tau-g) DR_TAU_G="$2"; shift 2 ;;
        --proxy-distance) PROXY_DISTANCE=1; shift ;;
        --proxy-competitive-threshold) PROXY_COMPETITIVE_THRESHOLD="$2"; shift 2 ;;
        --routing-only) ROUTING_ONLY=1; shift ;;
        --events-from) EVENTS_FROM="$2"; shift 2 ;;
        --require-routing-invariance) REQUIRE_ROUTING_INVARIANCE=1; shift ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

fail() { printf '[ERROR] %s\n' "$1" >&2; exit 2; }

need_dir() {
    [[ -d "$1" ]] || fail "missing directory: $1
        ($2)"
}

need_payload() {
    local path="$1" why="$2" size
    [[ -f "${path}" ]] || fail "missing file: ${path}
        (${why})"
    size="$(wc -c < "${path}" | tr -d ' ')"
    (( size > 255 )) || fail "file is a git-LFS pointer, not a payload: ${path} (${size} bytes)
        (${why})"
}

abspath() {
    if [[ -d "$1" ]]; then (cd "$1" && pwd); else printf '%s\n' "${1%/}"; fi
}

case "${ORDER}" in
    long_order3|lo3|o3|order3)     NORM="long_order3";    BENCH="Long_Sequence"; DEFAULT_LORA_R=8 ;;
    long_order4|lo4|o4|order4)     NORM="long_order4";    BENCH="Long_Sequence"; DEFAULT_LORA_R=8 ;;
    superni_order1|sni1|o1|order1) NORM="superni_order1"; BENCH="SuperNI";       DEFAULT_LORA_R=4 ;;
    superni_order2|sni2|o2|order2) NORM="superni_order2"; BENCH="SuperNI";       DEFAULT_LORA_R=4 ;;
    *) fail "unknown --order: ${ORDER} (expected long_order3|long_order4|superni_order1|superni_order2 or an alias)" ;;
esac
: "${LORA_R:=${DEFAULT_LORA_R}}"

PY_SCRIPT="${REPO_ROOT}/analysis/directional_risk.py"
[[ -f "${PY_SCRIPT}" ]] || fail "missing analysis script: ${PY_SCRIPT}"

# mirror the analysis script's own argument rules, but fail before any load
if [[ "${REQUIRE_ROUTING_INVARIANCE}" == "1" && -z "${EVENTS_FROM}" ]]; then
    fail "--require-routing-invariance only means something with --events-from"
fi
if [[ "${PROXY_DISTANCE}" == "1" && -z "${DR_TAU_G}" ]]; then
    fail "--proxy-distance requires --dr-tau-g (the eligibility gate it is measured against)"
fi

[[ -n "${RUN_DIR}" ]] || fail "--run-dir is required (a finished run: <...>/logs_and_outputs/<run_name>)"
need_dir "${RUN_DIR}" "--run-dir: finished run holding outputs/<r>-<task>/saved_weights"
RUN_DIR="$(abspath "${RUN_DIR}")"
RUN_NAME="$(basename "${RUN_DIR}")"

: "${EMB_DIR:=${REPO_ROOT}/data/embeddings_t5/t5-large/${BENCH}}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/c3_directional_risk/${RUN_NAME}}"

# ── task list: read from the repo's single source of truth, never re-typed ───
TASKS=()
while IFS= read -r line; do
    if [[ -n "${line}" ]]; then TASKS+=("${line}"); fi
done < <("${PYTHON_BIN}" -c 'import sys
sys.path.insert(0, sys.argv[1])
from src.sigroute.ablation.config import ORDERS, normalize_order
print("\n".join(ORDERS[normalize_order(sys.argv[2])]))' "${REPO_ROOT}" "${NORM}")
T="${#TASKS[@]}"
(( T > 1 )) || fail "could not resolve the task order for ${NORM} via src/sigroute/ablation/config.py using ${PYTHON_BIN}"
LAST_TASK="${TASKS[$(( T - 1 ))]}"
TASK_ORDER_CSV="$(IFS=','; printf '%s' "${TASKS[*]}")"

: "${TASK_CONFIG_DIR:=${REPO_ROOT}/data/t5_configs/gen_script_${NORM}_t5_configs/${LAST_TASK}}"

# ── preflight: stage 1 (routing) ─────────────────────────────────────────────
need_dir "${EMB_DIR}" "--emb-dir: <root>/<benchmark> holding <task>/test.npz"
# absolute from here on, so the echoed command reproduces from any working dir
EMB_DIR="$(abspath "${EMB_DIR}")"
for task in "${TASKS[@]}"; do
    need_payload "${EMB_DIR}/${task}/test.npz" \
        "held-out test embeddings for ${task}; produce them on the GPU machine with
         src/sigroute/embeddings/extract_t5.py --splits test, then copy the folder over"
done
need_payload "${RUN_DIR}/outputs/${T}-${LAST_TASK}/saved_weights/tbdpen_stats.npz" \
    "FINAL router snapshot: routing stage 1 replays every task's test split through it"

if [[ -n "${EVENTS_FROM}" ]]; then
    if [[ -d "${EVENTS_FROM}" ]]; then
        need_payload "${EVENTS_FROM}/events.json" "--events-from points at a directory; it must contain events.json"
    else
        [[ -f "${EVENTS_FROM}" ]] || fail "missing --events-from file: ${EVENTS_FROM}
        (pass the reference run's <out-dir>/events.json, or that directory)"
    fi
fi

# ── preflight: stage 2 (NLL) ─────────────────────────────────────────────────
if [[ "${ROUTING_ONLY}" == "1" ]]; then
    printf '[c3] --routing-only: stopping after events.json. This run is 0-GPU.\n'
    printf '[c3] --model / --data-dir / --task-config-dir are still forwarded (the script requires\n'
    printf '[c3] them) but nothing reads them on this path, so they are not checked here.\n'
else
    case "${MODEL}" in
        /*|./*|../*) need_dir "${MODEL}" "--model looks like a local path; copy the T5-Large weights over first" ;;
        *) printf '[c3] --model=%s is not a local path; assuming a Hugging Face hub id (needs network)\n' "${MODEL}" ;;
    esac
    need_dir "${DATA_DIR}" "--data-dir: CL_Benchmark root used to load the gold targets"
    need_dir "${TASK_CONFIG_DIR}" "--task-config-dir: the FINAL round's config dir (cumulative test list)"
    DATA_DIR="$(abspath "${DATA_DIR}")"
    TASK_CONFIG_DIR="$(abspath "${TASK_CONFIG_DIR}")"
    i=0
    while (( i < T )); do
        sw="${RUN_DIR}/outputs/$(( i + 1 ))-${TASKS[${i}]}/saved_weights"
        need_payload "${sw}/lora_weights_A.pt" "expert ${i} (${TASKS[${i}]}) — every round is needed for the NLL stage"
        need_payload "${sw}/lora_weights_B.pt" "expert ${i} (${TASKS[${i}]}) — every round is needed for the NLL stage"
        i=$(( i + 1 ))
    done
fi

if [[ -n "${DR_TAU_G}" ]]; then
    # Exact per-round (u,t) eligibility is reconstructed as "round t-1 router +
    # the task-t signature refitted from task t's TRAIN embeddings", so it needs
    # every intermediate router snapshot AND the train split, not just test.
    i=1
    while (( i < T )); do
        need_payload "${RUN_DIR}/outputs/${i}-${TASKS[$(( i - 1 ))]}/saved_weights/tbdpen_stats.npz" \
            "--dr-tau-g replays the round-$(( i - 1 )) router state that existed before ${TASKS[${i}]} was trained"
        need_payload "${EMB_DIR}/${TASKS[${i}]}/train.npz" \
            "--dr-tau-g refits ${TASKS[${i}]}'s signature from its TRAIN embeddings to rebuild the pre-training router"
        i=$(( i + 1 ))
    done
fi

mkdir -p "${OUT_DIR}"

# KMP_DUPLICATE_LIB_OK is not optional on macOS (see README).
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

CMD=(
    "${PYTHON_BIN}" "${PY_SCRIPT}"
    --run_dir "${RUN_DIR}"
    --model "${MODEL}"
    --data_dir "${DATA_DIR}"
    --task_config_dir "${TASK_CONFIG_DIR}"
    --emb_dir "${EMB_DIR}"
    --task_order "${TASK_ORDER_CSV}"
    --lora_r "${LORA_R}"
    --lora_alpha "${LORA_ALPHA}"
    --max_source_length "${MAX_SOURCE_LENGTH}"
    --max_target_length "${MAX_TARGET_LENGTH}"
    --device "${DEVICE}"
    --batch_size "${BATCH_SIZE}"
    --out "${OUT_DIR}"
)
if [[ "${ROUTING_ONLY}" == "1" ]]; then CMD+=(--routing_only); fi
if [[ -n "${EVENTS_FROM}" ]]; then CMD+=(--events-from "${EVENTS_FROM}"); fi
if [[ "${REQUIRE_ROUTING_INVARIANCE}" == "1" ]]; then CMD+=(--require-routing-invariance); fi
if [[ -n "${DR_TAU_G}" ]]; then CMD+=(--dr_tau_g "${DR_TAU_G}"); fi
if [[ "${PROXY_DISTANCE}" == "1" ]]; then
    CMD+=(--proxy_distance --proxy_competitive_threshold "${PROXY_COMPETITIVE_THRESHOLD}")
fi

printf '[c3] order=%s run=%s T=%d device=%s routing_only=%s\n' \
    "${NORM}" "${RUN_NAME}" "${T}" "${DEVICE}" "${ROUTING_ONLY}"
printf '[c3] out_dir=%s\n' "${OUT_DIR}"
printf '[c3] +'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"

printf '[c3] done. Reports are in %s (events.json, c_matrix.json).\n' "${OUT_DIR}"
printf '[c3] For the causal claim, score the matched DR-off branch on the SAME events:\n'
printf '[c3]   --events-from %s/events.json --require-routing-invariance\n' "${OUT_DIR}"
