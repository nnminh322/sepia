#!/usr/bin/env bash
# =============================================================================
# Appendix item C1 — measured routing latency (appendix section "Behaviour as
# the task sequence grows").
#
# REVIEWER POINTS ANSWERED
#   R1: "what is the routing overhead in ms/query?"
#   R2: "what happens at T = 50 or T = 100 tasks?"
#
# COST: GPU light. No training, no router fitting, no expert fitting. One
#   T5-Large load, then --max-num-instances test examples pushed through
#   (a) one frozen-encoder forward and (b) greedy generation. Minutes, not hours.
#
# WHAT THIS RUNNER MEASURES, AND WHAT THE APPENDIX MAY CLAIM FROM IT
#   analysis/routing_latency.py times two stages per batch:
#     encode  = backbone.frozen_embed(...)  [+ router.route(...) when --router]
#     generate = model.generate(..., num_beams=1)
#   The interpretive point the appendix leans on:
#     * The routing ENCODE pass is ONE adapter-free forward through the frozen
#       ENCODER only (backbone.frozen_embed: model.frozen_encoder, mean-pooled;
#       no LoRA expert is involved and the decoder is not run). It is the same
#       forward whether the system has seen 5 tasks or 100 — it does NOT grow
#       with T, so the measured number is already the T = 100 number. It does
#       include the (B, d) GPU->CPU copy that feeds the CPU-side router.
#     * The only T-dependent term is SCORING: O(M_t d (1 + r)) floating-point
#       work summed over the T stored signatures (M_t components each, d = 1024,
#       rank-r copula correction) on CPU. At the paper's K = 5 that is a few
#       hundred microseconds at T = 15 and single-digit milliseconds at T = 100.
#       That term is arithmetic, not an experiment; this runner only has to
#       establish the constant it multiplies.
#     * Generation stays dominant. Under one-hot routing the expert bank skips
#       every expert whose routing column is all zero (src/sigroute/expert/bank.py
#       MultiExpertLoRALinear.forward: `if torch.count_nonzero(col) == 0: continue`),
#       so the LoRA FLOPs per layer scale with the number of DISTINCT experts a
#       batch routes to, not with T. What does grow with T is that zero-column
#       scan itself: T tiny kernel launches per LoRA layer per decode step.
#       That is launch overhead, not FLOPs, and it must be described as such.
#   WHAT THIS DOES NOT COVER: routing_latency.py sends the whole batch to the
#   current expert, which is the best case for the skip above. A batch whose
#   queries route to k distinct experts pays k expert evaluations per layer.
#   Do not report the measured generation time as the mixed-routing time.
#
# REQUIRED ARTIFACTS (all checked before any work is done)
#   analysis/routing_latency.py                     — in this repo
#   --model                  T5-Large weights (local dir, or a HF hub id if the
#                            machine has network access)
#   --data-dir               data root holding CL_Benchmark/<Benchmark>/<task>
#   --task-config-dir        the per-task config dir; its BASENAME is the task
#                            name, e.g. data/t5_configs/gen_script_long_order3_t5_configs/wic
#   --current-lora           a round's saved_weights/ with lora_weights_A.pt and
#                            lora_weights_B.pt
#   --previous-lora          optional, comma-separated round dirs in ARRIVAL
#                            order; each also needs lora_weights_A/B.pt. Their
#                            count sets the expert-bank size, i.e. the T at which
#                            the measurement is taken.
#   --router                 optional dir with tbdpen_stats.npz; only then is the
#                            scoring term timed at all.
#   NOT needed: pred_cache, test-split .npz embeddings.
#
#   On the machine this file was written on, ONLY
#   data/embeddings_t5/t5-large/Long_Sequence exists. Every saved_weights/ round
#   directory and every router checkpoint has to be copied over from the GPU
#   machine first. This runner refuses immediately rather than dying three
#   minutes into a model load.
#
# EXAMPLE
#   bash appendix/runners/c1_routing_latency.sh \
#       --model /path/to/t5-large \
#       --task-config-dir data/t5_configs/gen_script_long_order3_t5_configs/wic \
#       --current-lora  <run>/outputs/15-wic/saved_weights \
#       --previous-lora <run>/outputs/1-yelp/saved_weights,<run>/outputs/2-amazon/saved_weights \
#       --router        <run>/outputs/15-wic/saved_weights \
#       --bsz 8 --bf16
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${MODEL:=google-t5/t5-large}"
: "${DATA_DIR:=${REPO_ROOT}/data/CL_Benchmark}"
: "${TASK_CONFIG_DIR:=}"
: "${CURRENT_LORA:=}"
: "${PREVIOUS_LORA:=}"
: "${ROUTER_DIR:=}"
: "${ROUTER_D:=1024}"
: "${BSZ:=8}"
: "${GEN_MAX_LEN:=50}"
: "${MAX_SOURCE_LENGTH:=512}"
: "${MAX_TARGET_LENGTH:=50}"
: "${MAX_NUM_INSTANCES:=200}"
: "${WARMUP_BATCHES:=2}"
: "${DEVICE:=cuda}"
: "${BF16:=0}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/c1_routing_latency}"

usage() {
    cat <<'EOF'
Usage: bash appendix/runners/c1_routing_latency.sh --task-config-dir DIR --current-lora DIR [options]

Required:
  --task-config-dir DIR   per-task config dir; basename is the task name
  --current-lora DIR      saved_weights/ of the round holding the current expert

Options:
  --model PATH_OR_ID      T5-Large weights            (default: google-t5/t5-large)
  --data-dir DIR          data root with CL_Benchmark (default: <repo>/data/CL_Benchmark)
  --previous-lora LIST    comma-separated earlier saved_weights dirs, arrival order
  --router DIR            dir with tbdpen_stats.npz; enables timing of the scoring term
  --router-d INT          frozen-encoder dim          (default: 1024)
  --bsz INT               eval batch size             (default: 8)
  --gen-max-len INT       max new tokens              (default: 50)
  --max-source-length INT                             (default: 512)
  --max-target-length INT                             (default: 50)
  --max-num-instances INT test examples to time       (default: 200)
  --warmup-batches INT    untimed warmup batches      (default: 2)
  --device STR            cuda | cpu | mps            (default: cuda)
  --bf16                  run the backbone in bfloat16
  --out-dir DIR           where the log is written    (default: <repo>/outputs/appendix/c1_routing_latency)
  -h, --help              this message

Every option also reads an environment variable of the same name in upper snake
case (MODEL, DATA_DIR, BSZ, ...); the command line wins.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --task-config-dir) TASK_CONFIG_DIR="$2"; shift 2 ;;
        --current-lora) CURRENT_LORA="$2"; shift 2 ;;
        --previous-lora) PREVIOUS_LORA="$2"; shift 2 ;;
        --router) ROUTER_DIR="$2"; shift 2 ;;
        --router-d) ROUTER_D="$2"; shift 2 ;;
        --bsz) BSZ="$2"; shift 2 ;;
        --gen-max-len) GEN_MAX_LEN="$2"; shift 2 ;;
        --max-source-length) MAX_SOURCE_LENGTH="$2"; shift 2 ;;
        --max-target-length) MAX_TARGET_LENGTH="$2"; shift 2 ;;
        --max-num-instances) MAX_NUM_INSTANCES="$2"; shift 2 ;;
        --warmup-batches) WARMUP_BATCHES="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --bf16) BF16=1; shift ;;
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
    # A real checkpoint, not a git-LFS pointer. Pointers are ~130 bytes and load
    # as garbage; this repo has been bitten by them before.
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

# ── preflight ────────────────────────────────────────────────────────────────
PY_SCRIPT="${REPO_ROOT}/analysis/routing_latency.py"
[[ -f "${PY_SCRIPT}" ]] || fail "missing analysis script: ${PY_SCRIPT}"

[[ -n "${TASK_CONFIG_DIR}" ]] || fail "--task-config-dir is required (its basename is the task name)"
[[ -n "${CURRENT_LORA}" ]] || fail "--current-lora is required (a round's saved_weights dir)"

case "${MODEL}" in
    /*|./*|../*)
        need_dir "${MODEL}" "--model looks like a local path; copy the T5-Large weights over first" ;;
    *)
        printf '[c1] --model=%s is not a local path; assuming a Hugging Face hub id (needs network)\n' "${MODEL}" ;;
esac

need_dir "${DATA_DIR}" "--data-dir must hold CL_Benchmark-style <Benchmark>/<task> folders"
need_dir "${TASK_CONFIG_DIR}" "--task-config-dir: one task's config folder, e.g. .../gen_script_long_order3_t5_configs/wic"
need_dir "${CURRENT_LORA}" "--current-lora: this round's saved_weights dir"
need_payload "${CURRENT_LORA}/lora_weights_A.pt" "current expert; copy the round dir from the GPU machine"
need_payload "${CURRENT_LORA}/lora_weights_B.pt" "current expert; copy the round dir from the GPU machine"
# absolute from here on, so the echoed command reproduces from any working dir
DATA_DIR="$(abspath "${DATA_DIR}")"
TASK_CONFIG_DIR="$(abspath "${TASK_CONFIG_DIR}")"
CURRENT_LORA="$(abspath "${CURRENT_LORA}")"

PREV_DIRS=()
PREV_ABS=()
if [[ -n "${PREVIOUS_LORA}" ]]; then
    IFS=',' read -r -a PREV_DIRS <<< "${PREVIOUS_LORA}"
    for prev in "${PREV_DIRS[@]}"; do
        [[ -n "${prev}" ]] || fail "--previous-lora contains an empty entry: '${PREVIOUS_LORA}'"
        need_dir "${prev}" "--previous-lora entry (arrival order matters: earliest first)"
        need_payload "${prev}/lora_weights_A.pt" "previous expert ${prev}"
        need_payload "${prev}/lora_weights_B.pt" "previous expert ${prev}"
        PREV_ABS+=("$(abspath "${prev}")")
    done
    PREVIOUS_LORA="$(IFS=','; printf '%s' "${PREV_ABS[*]}")"
fi
N_PREV="${#PREV_DIRS[@]}"
N_EXPERTS=$(( N_PREV + 1 ))

if [[ -n "${ROUTER_DIR}" ]]; then
    need_dir "${ROUTER_DIR}" "--router: dir holding tbdpen_stats.npz"
    need_payload "${ROUTER_DIR}/tbdpen_stats.npz" "router signatures; without this the scoring term is NOT timed"
    ROUTER_DIR="$(abspath "${ROUTER_DIR}")"
else
    printf '[c1] no --router given: the O(M_t d (1+r)) scoring term will NOT be timed,\n'
    printf '[c1] only the adapter-free encode pass. Pass --router to price both.\n'
fi

mkdir -p "${OUT_DIR}"

# ── environment ──────────────────────────────────────────────────────────────
# KMP_DUPLICATE_LIB_OK is not optional on macOS (see README): the OpenMP runtime
# is loaded twice and aborts otherwise.
export KMP_DUPLICATE_LIB_OK=TRUE
# OMP_NUM_THREADS is PART OF THE MEASUREMENT: the router scoring term runs on
# CPU, so its wall clock depends on this. It is pinned to 1 for reproducibility
# and stated in the log; override it deliberately, never by accident.
: "${OMP_NUM_THREADS:=1}"
export OMP_NUM_THREADS
export PYTHONUNBUFFERED=1

TASK_NAME="$(basename "${TASK_CONFIG_DIR}")"
LOG_PATH="${OUT_DIR}/routing_latency_${TASK_NAME}_T${N_EXPERTS}_bsz${BSZ}.log"

CMD=(
    "${PYTHON_BIN}" "${PY_SCRIPT}"
    --model_name_or_path "${MODEL}"
    --data_dir "${DATA_DIR}"
    --task_config_dir "${TASK_CONFIG_DIR}"
    --current_lora_path "${CURRENT_LORA}"
    --router_d "${ROUTER_D}"
    --eval_bsz "${BSZ}"
    --gen_max_len "${GEN_MAX_LEN}"
    --max_source_length "${MAX_SOURCE_LENGTH}"
    --max_target_length "${MAX_TARGET_LENGTH}"
    --max_num_instances "${MAX_NUM_INSTANCES}"
    --warmup_batches "${WARMUP_BATCHES}"
    --device "${DEVICE}"
)
if [[ -n "${PREVIOUS_LORA}" ]]; then CMD+=(--previous_lora_path "${PREVIOUS_LORA}"); fi
if [[ -n "${ROUTER_DIR}" ]]; then CMD+=(--router_path "${ROUTER_DIR}"); fi
if [[ "${BF16}" == "1" ]]; then CMD+=(--bf16); fi

printf '[c1] task=%s experts_in_bank=%d device=%s bf16=%s OMP_NUM_THREADS=%s\n' \
    "${TASK_NAME}" "${N_EXPERTS}" "${DEVICE}" "${BF16}" "${OMP_NUM_THREADS}"
printf '[c1] log=%s\n' "${LOG_PATH}"
printf '[c1] +'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}" 2>&1 | tee "${LOG_PATH}"

printf '[c1] done. The appendix table reads encode / generate ms per sample off %s\n' "${LOG_PATH}"
printf '[c1] The T=50/100 row is arithmetic on the scoring term, not another run — see this header.\n'
