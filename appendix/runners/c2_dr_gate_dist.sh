#!/usr/bin/env bash
# =============================================================================
# Appendix item C2 — empirical distribution of the DR gate scalars c, kappa and
# c*kappa (appendix section "Inside the directed regularizer").
#
# REVIEWER POINTS ANSWERED
#   R1 question 3: "what happens when kappa is moderate, say 0.3-0.5?"
#   R2 con #6 / R4 con #6: "when two tasks genuinely conflict, this gated
#     regulariser does nothing" — i.e. the mechanism is decorative.
#
# COST: GPU light. No training. Per stage: one T5-Large load with the frozen
#   expert bank of tasks 0..t, then ONE no-grad teacher-forward over the whole
#   train split of task t (batched, no generation). One process per stage;
#   `--stage all` launches T-1 of them in sequence, so budget accordingly.
#
# THE READING OF THE RESULT, STATED IN ADVANCE
#   The appendix will argue: if the probability mass of kappa (and hence of
#   c*kappa) sits at LOW values exactly on the task pairs that conflict, then
#   the regulariser switches ITSELF off where transfer would be harmful. That is
#   the designed behaviour of the gate, not a failure of it — a directed
#   reclaim term is not allowed to force two conflicting tasks to agree.
#   Stating that in advance is only honest if the measurement can refute it, so
#   note precisely what refutation looks like in this report:
#     * mass concentrated at MODERATE/HIGH kappa together with high c would mean
#       DR fires hard on pairs it should be cautious about — the gate is not
#       doing the job claimed for it;
#     * n_valid / n_total ~ 0 at every stage (the tau_g overlap gate admitting
#       almost nothing) would make the "it switches itself off" defence vacuous:
#       the term would be inert everywhere, conflict or not, and the appendix
#       must say so rather than claim selectivity;
#     * the 0.3-0.5 kappa band R1 asks about is read straight off the
#       "kappa" histogram bins in the JSON, NOT summarised away by the mean.
#   WHAT THIS DOES NOT COVER: this measures the gate INPUTS, not the effect of
#   the loss term on the final metric. The causal claim needs C3 / the DR-off
#   splice; a gate histogram alone cannot establish that DR helps.
#
# REQUIRED ARTIFACTS
#   analysis/dr_gate_dist.py used to resolve EVERY path from a single --root
#   container laid out the PRE-refactor way (<root>/logs_and_outputs,
#   <root>/embeddings_t5, <root>/CL_Benchmark, <root>/t5_configs). No such root
#   exists any more: runs live under outputs/ and the frozen inputs under data/,
#   so the only way this used to run was a human hand-making symlinks under
#   outputs/. The analysis script now takes each path separately and this runner
#   passes all four explicitly:
#     <run-dir>/outputs/<r>-<task>/saved_weights/
#            lora_weights_A.pt, lora_weights_B.pt   for rounds 1..t+1
#            tbdpen_stats.npz                        for round t+1
#     <emb-dir>/<task>/train.npz          (default <root>/data/embeddings_t5/t5-large/<Benchmark>)
#     <data-dir>/                         (default <root>/data/CL_Benchmark)
#     <t5-configs>/gen_script_<order>_t5_configs/<task>/   (default <root>/data/t5_configs)
#   plus the T5-Large weights at --model.
#
#   --root now means only "the checkout whose src/ the analysis script imports":
#   dr_gate_dist.py does sys.path.insert(0, root), so if <root>/src exists THAT
#   copy of the package shadows this repository's src/. The runner prints which
#   one will win — check it before trusting a number.
#
#   On the machine this file was written on, ONLY
#   data/embeddings_t5/t5-large/Long_Sequence exists (train.npz only) and there
#   is no completed run: the run directory has to be copied from the GPU machine
#   first. This runner refuses immediately instead of dying inside a model load.
#
# EXAMPLE
#   bash appendix/runners/c2_dr_gate_dist.sh \
#       --run-dir /data/kaggle_out/sepia/logs_and_outputs/sigroute_t5l_long_order3_s42 \
#       --order long_order3 --stage all --model /path/to/t5-large
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${RUN_DIR:=}"
# --root used to be the single pre-refactor container every path hung off; it is
# now just the checkout dr_gate_dist.py imports src/ from, and the four data
# paths below default to the post-refactor layout inside it.
: "${ROOT:=${REPO_ROOT}}"
: "${RUN:=}"
: "${ORDER:=long_order3}"
: "${STAGE:=}"
: "${TASK:=}"
: "${EMB_DIR:=}"
: "${DATA_DIR:=}"
: "${T5_CONFIGS:=}"
: "${MODEL:=google-t5/t5-large}"
: "${TAU_G:=0.8}"
: "${KAPPA_FLOOR:=0.0}"
: "${DEVICE:=cuda}"
: "${BATCH:=48}"
: "${NBINS:=20}"
: "${MAX_SOURCE_LENGTH:=512}"
# 50, not the script's own 128: configs/t5_sepia_defaults.env trains these runs
# with MAX_TARGET_LENGTH=50, and kappa is a training-time quantity. A different
# truncation measures a gate the trainer never saw.
: "${MAX_TARGET_LENGTH:=50}"
: "${LORA_R:=}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/c2_dr_gate_dist}"

usage() {
    cat <<'EOF'
Usage: bash appendix/runners/c2_dr_gate_dist.sh --run-dir DIR --order ORDER (--stage N|all | --task NAME) [options]

Required:
  --run-dir DIR      a finished run directory (holding outputs/<r>-<task>/...).
                     Default: <root>/outputs/logs_and_outputs/<run>, where the
                     default run name is sigroute_t5l_<order>_s42.
  --order ORDER      long_order3|long_order4|superni_order1|superni_order2
                     (aliases o3/order3/lo3, o4/order4/lo4, o1/order1/sni1, o2/order2/sni2)
  one of:
  --stage N          arrival index t of the task being trained, 1 <= t <= T-1
  --stage all        sweep every stage 1..T-1, one python process each
  --task NAME        same thing addressed by task name instead of index

Options:
  --model PATH_OR_ID  T5-Large weights           (default: google-t5/t5-large)
  --root DIR          checkout whose src/ the analysis script imports, and the
                      base of the four defaults below (default: this repo)
  --emb-dir DIR       <task>/train.npz live here
                      (default: <root>/data/embeddings_t5/t5-large/<Benchmark>)
  --data-dir DIR      CL_Benchmark root         (default: <root>/data/CL_Benchmark)
  --t5-configs DIR    t5_configs root           (default: <root>/data/t5_configs)
  --tau-g FLOAT       DR overlap gate            (default: 0.8)
  --kappa-floor FLOAT                            (default: 0.0)
  --device STR        cuda | cpu | mps           (default: cuda)
  --batch INT         teacher-forward batch      (default: 48)
  --nbins INT         histogram bins over [0,1]  (default: 20)
  --max-source-length INT                        (default: 512)
  --max-target-length INT                        (default: 50, matches training)
  --lora-r INT        expert bank rank           (default: the script's own 8 Long / 4 SuperNI)
  --out-dir DIR       JSON reports land here     (default: <repo>/outputs/appendix/c2_dr_gate_dist)
  -h, --help          this message

Every option also reads an environment variable of the same name in upper snake
case (RUN_DIR, ORDER, STAGE, ...); the command line wins.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --root) ROOT="$2"; shift 2 ;;
        --run) RUN="$2"; shift 2 ;;
        --order) ORDER="$2"; shift 2 ;;
        --stage) STAGE="$2"; shift 2 ;;
        --task) TASK="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --t5-configs) T5_CONFIGS="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --tau-g) TAU_G="$2"; shift 2 ;;
        --kappa-floor) KAPPA_FLOOR="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --batch) BATCH="$2"; shift 2 ;;
        --nbins) NBINS="$2"; shift 2 ;;
        --max-source-length) MAX_SOURCE_LENGTH="$2"; shift 2 ;;
        --max-target-length) MAX_TARGET_LENGTH="$2"; shift 2 ;;
        --lora-r) LORA_R="$2"; shift 2 ;;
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

# ── order → canonical name, the token dr_gate_dist.py accepts, and benchmark ──
case "${ORDER}" in
    long_order3|lo3|o3|order3)          NORM="long_order3";    DR_ORDER="order3";         BENCH="Long_Sequence" ;;
    long_order4|lo4|o4|order4)          NORM="long_order4";    DR_ORDER="order4";         BENCH="Long_Sequence" ;;
    superni_order1|sni1|o1|order1)      NORM="superni_order1"; DR_ORDER="superni_order1"; BENCH="SuperNI" ;;
    superni_order2|sni2|o2|order2)      NORM="superni_order2"; DR_ORDER="superni_order2"; BENCH="SuperNI" ;;
    *) fail "unknown --order: ${ORDER} (expected long_order3|long_order4|superni_order1|superni_order2 or an alias)" ;;
esac

PY_SCRIPT="${REPO_ROOT}/analysis/dr_gate_dist.py"
[[ -f "${PY_SCRIPT}" ]] || fail "missing analysis script: ${PY_SCRIPT}"

# ── resolve every path the analysis script needs, each one independently ─────
# Was: one --root container holding logs_and_outputs/ + embeddings_t5/ +
# CL_Benchmark/ + t5_configs/, with --run-dir's grandparent taken as that root.
# After the refactor no such container exists (runs are under outputs/, inputs
# under data/), so that derivation produced <repo>/outputs and only worked when
# somebody hand-made symlinks in it. Each path is resolved and passed separately
# now, defaulting to where the artefacts actually live.
need_dir "${ROOT}" "--root: the checkout whose src/ analysis/dr_gate_dist.py imports"
ROOT="$(abspath "${ROOT}")"

if [[ -n "${RUN_DIR}" ]]; then
    need_dir "${RUN_DIR}" "--run-dir: a finished run directory"
    RUN_DIR="$(abspath "${RUN_DIR}")"
    DERIVED_RUN="$(basename "${RUN_DIR}")"
    if [[ -n "${RUN}" && "${RUN}" != "${DERIVED_RUN}" ]]; then
        fail "--run and --run-dir disagree: --run=${RUN}, basename(--run-dir)=${DERIVED_RUN}"
    fi
    RUN="${DERIVED_RUN}"
else
    : "${RUN:=sigroute_t5l_${NORM}_s42}"
    RUN_DIR="${ROOT}/outputs/logs_and_outputs/${RUN}"
    need_dir "${RUN_DIR}" "run directory derived from --root and --run; pass --run-dir for a run copied elsewhere"
fi

: "${DATA_DIR:=${ROOT}/data/CL_Benchmark}"
: "${T5_CONFIGS:=${ROOT}/data/t5_configs}"
: "${EMB_DIR:=${ROOT}/data/embeddings_t5/t5-large/${BENCH}}"

need_dir "${DATA_DIR}" "dr_gate_dist.py loads train examples from --data_dir (default <root>/data/CL_Benchmark)"
need_dir "${T5_CONFIGS}/gen_script_${NORM}_t5_configs" "per-task T5 configs for ${NORM} (--t5-configs)"
need_dir "${EMB_DIR}" "frozen T5 embeddings for ${BENCH} (--emb-dir)"
DATA_DIR="$(abspath "${DATA_DIR}")"
T5_CONFIGS="$(abspath "${T5_CONFIGS}")"
EMB_DIR="$(abspath "${EMB_DIR}")"

if [[ "${ROOT}" != "${REPO_ROOT}" && -d "${ROOT}/src" ]]; then
    printf '[c2] NOTE: dr_gate_dist.py prepends --root to sys.path and %s/src exists,\n' "${ROOT}"
    printf '[c2]       so THAT package copy shadows %s/src for this run.\n' "${REPO_ROOT}"
fi

case "${MODEL}" in
    /*|./*|../*) need_dir "${MODEL}" "--model looks like a local path; copy the T5-Large weights over first" ;;
    *) printf '[c2] --model=%s is not a local path; assuming a Hugging Face hub id (needs network)\n' "${MODEL}" ;;
esac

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
LAST_STAGE=$(( T - 1 ))

# ── stage selection ──────────────────────────────────────────────────────────
if [[ -n "${TASK}" ]]; then
    [[ -z "${STAGE}" ]] || fail "give either --stage or --task, not both"
    idx=0
    STAGE=""
    while (( idx < T )); do
        if [[ "${TASKS[${idx}]}" == "${TASK}" ]]; then STAGE="${idx}"; break; fi
        idx=$(( idx + 1 ))
    done
    [[ -n "${STAGE}" ]] || fail "--task ${TASK} is not in order ${NORM}"
    (( STAGE >= 1 )) || fail "--task ${TASK} is the FIRST task of ${NORM}: at stage 0 there is no
        older expert, so the DR gate does not exist. Pick a later task."
fi
[[ -n "${STAGE}" ]] || fail "one of --stage N, --stage all, or --task NAME is required
        (valid stages for ${NORM}: 1..${LAST_STAGE})"

STAGES=()
if [[ "${STAGE}" == "all" ]]; then
    s=1
    while (( s <= LAST_STAGE )); do STAGES+=("${s}"); s=$(( s + 1 )); done
    printf '[c2] --stage all: %d python processes, one per stage 1..%d\n' "${#STAGES[@]}" "${LAST_STAGE}"
else
    [[ "${STAGE}" =~ ^[0-9]+$ ]] || fail "--stage must be an integer or 'all', got: ${STAGE}"
    (( STAGE >= 1 && STAGE <= LAST_STAGE )) || fail "--stage must be in [1, ${LAST_STAGE}] for ${NORM}, got ${STAGE}"
    STAGES=("${STAGE}")
fi

# ── preflight EVERY selected stage before running any of them ────────────────
need_payload "${EMB_DIR}/${TASKS[0]}/train.npz" "first task's train embeddings; dr_gate_dist.py probes it for d"
for t in "${STAGES[@]}"; do
    task_t="${TASKS[${t}]}"
    need_payload "${EMB_DIR}/${task_t}/train.npz" "stage ${t} query embeddings"
    need_dir "${T5_CONFIGS}/gen_script_${NORM}_t5_configs/${task_t}" "stage ${t} task config dir"
    need_payload "${RUN_DIR}/outputs/$(( t + 1 ))-${task_t}/saved_weights/tbdpen_stats.npz" \
        "router snapshot at the end of stage ${t}"
    i=0
    while (( i <= t )); do
        sw="${RUN_DIR}/outputs/$(( i + 1 ))-${TASKS[${i}]}/saved_weights"
        need_payload "${sw}/lora_weights_A.pt" "frozen expert ${i} needed by the stage-${t} teacher-forward"
        need_payload "${sw}/lora_weights_B.pt" "frozen expert ${i} needed by the stage-${t} teacher-forward"
        i=$(( i + 1 ))
    done
done

mkdir -p "${OUT_DIR}"

# KMP_DUPLICATE_LIB_OK is not optional on macOS (see README). OMP_NUM_THREADS=1
# keeps the k-means / BLAS paths inside the router load deterministic in cost.
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

printf '[c2] order=%s run=%s root=%s\n' "${NORM}" "${RUN}" "${ROOT}"
printf '[c2] run_dir=%s\n' "${RUN_DIR}"
printf '[c2] emb_dir=%s\n' "${EMB_DIR}"
printf '[c2] data_dir=%s t5_configs=%s\n' "${DATA_DIR}" "${T5_CONFIGS}"
printf '[c2] stages=%s tau_g=%s device=%s out_dir=%s\n' "${STAGES[*]}" "${TAU_G}" "${DEVICE}" "${OUT_DIR}"

for t in "${STAGES[@]}"; do
    task_t="${TASKS[${t}]}"
    out_path="$(printf '%s/dr_gate_dist_%s_stage%02d_%s.json' "${OUT_DIR}" "${RUN}" "${t}" "${task_t}")"
    CMD=(
        "${PYTHON_BIN}" "${PY_SCRIPT}"
        --root "${ROOT}"
        --order "${DR_ORDER}"
        --model "${MODEL}"
        --stage "${t}"
        --run "${RUN}"
        --run_dir "${RUN_DIR}"
        --emb_dir "${EMB_DIR}"
        --data_dir "${DATA_DIR}"
        --t5_configs "${T5_CONFIGS}"
        --tau_g "${TAU_G}"
        --kappa_floor "${KAPPA_FLOOR}"
        --device "${DEVICE}"
        --batch "${BATCH}"
        --nbins "${NBINS}"
        --max_source_length "${MAX_SOURCE_LENGTH}"
        --max_target_length "${MAX_TARGET_LENGTH}"
        --out "${out_path}"
    )
    if [[ -n "${LORA_R}" ]]; then CMD+=(--lora_r "${LORA_R}"); fi
    printf '[c2] stage=%d task=%s\n' "${t}" "${task_t}"
    printf '[c2] +'
    printf ' %q' "${CMD[@]}"
    printf '\n'
    "${CMD[@]}"
    printf '[c2] wrote %s\n' "${out_path}"
done

printf '[c2] done. Read the "kappa" histogram bins (not the mean) for the 0.3-0.5 band,\n'
printf '[c2] and read n_valid/n_total before claiming the gate is selective rather than inert.\n'
