#!/bin/bash
# =============================================================================
# Standalone continual evaluation for sepia/TIL (Pha 3 of old_idea.md).
#
# Runs the SLOW continual prediction SEPARATELY from training. Because greedy
# generation is deterministic and each round t is fully reconstructed from
# saved files (adapters 1..t + router t + frozen backbone), this produces
# results BIT-IDENTICAL to in-pipeline prediction.
#
# Prerequisite: training already ran (e.g. via run_sepia_trace_llama_cl.sh with
# SKIP_CONTINUAL_PREDICT_AFTER_TRAIN=1), so each task has a complete
# outputs/<N>-<task>/saved_weights/ (adapter + sepia_router).
#
# Usage (mirror the training command):
#   bash scripts/run_sepia_trace_llama_eval.sh \
#     --order superni_order1 \
#     --data_dir .../CL_Benchmark/SuperNI \
#     --config configs/superni_llama_defaults.env \
#     --model /path/to/llama \
#     --num_gpus 1 \
#     --run_name sepia_superni_order1_fix
#
# Options:
#   --eval_split test|dev        Default: test
#   --eval_round N               Only evaluate round N (0-based). Default: all rounds.
#   --require_strict_causal       Reject checkpoints without the causal SigRoute manifest.
#   --expected_causal_run_contract SHA256
#                              Require the exact training-stream contract.
#   --oracle_current_task_only   Evaluate each task's own expert into predictions_oracle/.
#   --seed N                     Must match the strict training seed.
#   --dry_run
# =============================================================================

set -euo pipefail

export WANDB_MODE=${WANDB_MODE:-offline}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONTINUAL_DIR="$(cd "${REPO_ROOT}/../.." && pwd)"
DEFAULT_CONFIG="${REPO_ROOT}/configs/trace_sigroute_strict_defaults.env"

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }

# ── Source config (same file as training) ─────────────────────────────────────
CONFIG_PATH=""
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
    if [[ "${ARGS[$i]}" == "--config" ]]; then
        CONFIG_PATH="${ARGS[$((i + 1))]}"
    fi
done
if [[ -z "${CONFIG_PATH}" && -f "${DEFAULT_CONFIG}" ]]; then
    CONFIG_PATH="${DEFAULT_CONFIG}"
fi
if [[ -n "${CONFIG_PATH}" ]]; then
    [[ -f "${CONFIG_PATH}" ]] || { echo "[ERROR] Config not found: ${CONFIG_PATH}" >&2; exit 1; }
    # shellcheck source=/dev/null
    source "${CONFIG_PATH}"
fi

: "${PYTHON_BIN:=python}"
: "${MODEL_NAME_OR_PATH:=meta-llama/Llama-2-7b-chat-hf}"
: "${ORDER:=order1}"
: "${TRACE_DATA_DIR:=}"
# Refactor leftover: the shipped DeepSpeed config lives in <root>/configs;
# CONTINUAL_DIR (<root>/../..) resolves outside the repository.
: "${DS_CONFIG:=${REPO_ROOT}/configs/ds_configs/stage2.config}"
# Refactor leftover: run root moved to <root>/outputs/logs_and_outputs. This is
# the READ side of the runs run_sepia_trace_llama_cl.sh writes under its LOG_DIR.
: "${LOG_DIR:=${REPO_ROOT}/outputs/logs_and_outputs}"
: "${RUN_NAME:=}"
: "${NUM_GPUS:=1}"
: "${LORA_R:=8}"
: "${LORA_ALPHA:=32}"
: "${LORA_DROPOUT:=0.10}"
: "${LORA_TARGET_LAYER_START:=4}"
: "${LORA_TARGET_LAYER_END:=32}"
: "${TRAIN_LORA_ONLY:=1}"
: "${TOKENIZER_USE_FAST:=1}"
: "${TOKENIZER_TRUNCATION_SIDE:=left}"
: "${PER_DEVICE_EVAL_BATCH_SIZE:=16}"
: "${PER_DEVICE_EVAL_BATCH_SIZE_BY_TASK:=MeetingBank=2,Py150=4,20Minuten=4}"
: "${MAX_SOURCE_LENGTH:=1024}"
: "${MAX_TARGET_LENGTH:=50}"
: "${MAX_NEW_TOKENS:=50}"
: "${MAX_EVAL_SAMPLES:=}"
: "${SRT_SHRINKAGE:=ridge}"
: "${SRT_PROFILE:=runtime_llama}"
: "${SRT_K_COMPONENTS:=5}"   # K_max of main.tex:229; must match the train side
: "${TOPOLOGY_K:=4}"
: "${ENERGY_HIDDEN:=128}"
: "${TIL_DEGRADATION:=0}"   # main.tex:229 describes no K_t=1 collapse
: "${ROUTER_TYPE:=tbdpen}"
: "${USE_AUTH_TOKEN_FLAG:=--use_auth_token}"
: "${SEED:=1234}"
: "${EVAL_SPLIT:=test}"
: "${EVAL_ROUND:=}"
: "${DRY_RUN:=0}"
: "${REQUIRE_STRICT_CAUSAL:=0}"
: "${EXPECTED_DR_ENABLED:=0}"
: "${EXPECTED_DR_ETA:=0.5}"
: "${EXPECTED_DR_TAU_G:=0.0}"   # main.tex:398 u* = argmax over ALL u<t.
# This value is compared for EQUALITY against the checkpoint manifest, so while
# it stayed at 0.8 the eval phase REFUSED every paper-conformant run.
: "${EXPECTED_DR_KAPPA_FLOOR:=0.0}"
: "${EXPECTED_CAUSAL_RUN_CONTRACT:=}"
: "${ORACLE_CURRENT_TASK_ONLY:=0}"

# ── Parse CLI (overrides config) ──────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) shift 2 ;;
        --order) ORDER="$2"; shift 2 ;;
        --data_dir|--trace_data_dir) TRACE_DATA_DIR="$2"; shift 2 ;;
        --model|--model_name_or_path) MODEL_NAME_OR_PATH="$2"; shift 2 ;;
        --num_gpus) NUM_GPUS="$2"; shift 2 ;;
        --log_dir) LOG_DIR="$2"; shift 2 ;;
        --run_name) RUN_NAME="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --eval_split) EVAL_SPLIT="$2"; shift 2 ;;
        --eval_round) EVAL_ROUND="$2"; shift 2 ;;
        --srt_K_components) SRT_K_COMPONENTS="$2"; shift 2 ;;
        --topology_k) TOPOLOGY_K="$2"; shift 2 ;;
        --energy_hidden) ENERGY_HIDDEN="$2"; shift 2 ;;
        --require_strict_causal) REQUIRE_STRICT_CAUSAL=1; shift ;;
        --expected_dr_enabled) EXPECTED_DR_ENABLED="$2"; shift 2 ;;
        --expected_dr_eta) EXPECTED_DR_ETA="$2"; shift 2 ;;
        --expected_dr_tau_g) EXPECTED_DR_TAU_G="$2"; shift 2 ;;
        --expected_dr_kappa_floor) EXPECTED_DR_KAPPA_FLOOR="$2"; shift 2 ;;
        --expected_causal_run_contract) EXPECTED_CAUSAL_RUN_CONTRACT="$2"; shift 2 ;;
        --oracle_current_task_only) ORACLE_CURRENT_TASK_ONLY=1; shift ;;
        --deepspeed_config|--ds_config) DS_CONFIG="$2"; shift 2 ;;
        --eval_batch_size|--per_device_eval_batch_size) PER_DEVICE_EVAL_BATCH_SIZE="$2"; shift 2 ;;
        --dry_run) DRY_RUN=1; shift ;;
        --use_auth_token) USE_AUTH_TOKEN_FLAG="--use_auth_token"; shift ;;
        --no_auth_token) USE_AUTH_TOKEN_FLAG=""; shift ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ ! -f "${DS_CONFIG:-}" ]]; then
    if [[ -f "${REPO_ROOT}/configs/ds_configs/stage2.config" ]]; then
        DS_CONFIG="${REPO_ROOT}/configs/ds_configs/stage2.config"
    elif [[ -f "${REPO_ROOT}/gainlora/configs/ds_configs/stage2.config" ]]; then
        DS_CONFIG="${REPO_ROOT}/gainlora/configs/ds_configs/stage2.config"
    fi
fi

# ── Resolve task order (must match training) ─────────────────────────────────
case "${ORDER}" in
    order1|orderl|trace|trace1|tracer1|canonical|standard)
        ORDER_KEY="order1"
        TASK_ORDER=(C-STANCE FOMC MeetingBank Py150 ScienceQA NumGLUE-cm NumGLUE-ds 20Minuten) ;;
    order2|trace2|tracer2)
        ORDER_KEY="order2"
        TASK_ORDER=(NumGLUE-cm NumGLUE-ds FOMC 20Minuten C-STANCE Py150 MeetingBank ScienceQA) ;;
    superni_order1|superni1|sni1|sni_order1)
        ORDER_KEY="superni_order1"
        TASK_ORDER=(
            task1572_samsum_summary task363_sst2_polarity_classification
            task1290_xsum_summarization task181_outcome_extraction
            task002_quoref_answer_generation task1510_evalution_relation_extraction
            task639_multi_woz_user_utterance_generation task1729_personachat_generate_next
            task073_commonsenseqa_answer_generation task1590_diplomacy_text_generation
            task748_glucose_reverse_cause_event_detection task511_reddit_tifu_long_text_summarization
            task591_sciq_answer_generation task1687_sentiment140_classification
            task875_emotion_classification) ;;
    superni_order2|superni2|sni2|sni_order2)
        ORDER_KEY="superni_order2"
        TASK_ORDER=(
            task748_glucose_reverse_cause_event_detection task073_commonsenseqa_answer_generation
            task1590_diplomacy_text_generation task639_multi_woz_user_utterance_generation
            task1572_samsum_summary task1687_sentiment140_classification
            task591_sciq_answer_generation task363_sst2_polarity_classification
            task1510_evalution_relation_extraction task1729_personachat_generate_next
            task181_outcome_extraction task511_reddit_tifu_long_text_summarization
            task002_quoref_answer_generation task1290_xsum_summarization
            task875_emotion_classification) ;;
    long_order3|lo3|long3)
        ORDER_KEY="long_order3"
        TASK_ORDER=(
            yelp amazon mnli cb copa
            qqp rte imdb sst2 dbpedia
            agnews yahoo multirc boolq wic) ;;
    long_order4|lo4|long4)
        ORDER_KEY="long_order4"
        TASK_ORDER=(
            mnli cb wic copa qqp
            boolq rte imdb yelp amazon
            sst2 dbpedia agnews multirc yahoo) ;;
    *)
        echo "[ERROR] Unknown order: ${ORDER}" >&2; exit 1 ;;
esac

[[ -z "${RUN_NAME}" ]] && RUN_NAME="sepia_trace_${ORDER_KEY}_llama"
TASK_ORDER_STR=$(IFS=','; echo "${TASK_ORDER[*]}")
NUM_TASKS=${#TASK_ORDER[@]}
OUTPUTS_DIR="${LOG_DIR}/${RUN_NAME}/outputs"
if [[ "${ORACLE_CURRENT_TASK_ONLY}" -eq 1 ]]; then
    PREDICTIONS_DIR="${LOG_DIR}/${RUN_NAME}/predictions_oracle"
else
    PREDICTIONS_DIR="${LOG_DIR}/${RUN_NAME}/predictions"
fi
mkdir -p "${PREDICTIONS_DIR}"

causal_checkpoint_complete() {
    local checkpoint_path="$1"
    local arrival_prefix="$2"
    "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/evaluation/checkpointing.py" causal-checkpoint-complete \
        --path "${checkpoint_path}" \
        --router_type "${ROUTER_TYPE}" \
        --arrival_prefix "${arrival_prefix}" \
        --dr_enabled "${EXPECTED_DR_ENABLED}" \
        --dr_eta "${EXPECTED_DR_ETA}" \
        --dr_tau_g "${EXPECTED_DR_TAU_G}" \
        --dr_kappa_floor "${EXPECTED_DR_KAPPA_FLOOR}" \
        --causal_run_contract "${EXPECTED_CAUSAL_RUN_CONTRACT}"
}

if [[ "${REQUIRE_STRICT_CAUSAL}" -eq 1 && -z "${EXPECTED_CAUSAL_RUN_CONTRACT}" ]]; then
    echo "[ERROR] --expected_causal_run_contract is required with --require_strict_causal; invoke evaluation through run_sepia_trace_llama_cl.sh --phase eval." >&2
    exit 2
fi

task_override() {
    local csv="$1" task="$2" default="$3" item key value
    IFS=',' read -r -a _items <<< "${csv}"
    for item in "${_items[@]+"${_items[@]}"}"; do
        item="${item//[[:space:]]/}"
        [[ -z "${item}" || "${item}" != *=* ]] && continue
        key="${item%%=*}"; value="${item#*=}"
        [[ "${key}" == "${task}" ]] && { printf '%s' "${value}"; return 0; }
    done
    printf '%s' "${default}"
}

log "=================================================="
log "SEPIA/TIL Continual EVAL (standalone, Pha 3)"
log "ORDER:      ${ORDER_KEY}  (${NUM_TASKS} tasks)"
log "RUN_NAME:   ${RUN_NAME}"
log "SPLIT:      ${EVAL_SPLIT}"
log "OUTPUTS:    ${OUTPUTS_DIR}"
log "ROUNDS:     ${EVAL_ROUND:-all}"
log "CAUSAL:     require_strict=${REQUIRE_STRICT_CAUSAL}, expected_dr=${EXPECTED_DR_ENABLED}, contract=${EXPECTED_CAUSAL_RUN_CONTRACT:-<none>}"
log "MODE:       $([[ "${ORACLE_CURRENT_TASK_ONLY}" -eq 1 ]] && echo task-ID-oracle || echo routed)"
log "=================================================="

AUTH_ARGS=()
[[ -n "${USE_AUTH_TOKEN_FLAG}" ]] && AUTH_ARGS=("${USE_AUTH_TOKEN_FLAG}")

# ── Reconstruct previous_lora accumulation, evaluate each round ───────────────
PREVIOUS_LORA_PATHS=""
for ((TASK_ID = 0; TASK_ID < NUM_TASKS; TASK_ID++)); do
    TASK_NAME="${TASK_ORDER[$TASK_ID]}"
    TASK_NUM=$((TASK_ID + 1))
    OUTPUT_DIR="${OUTPUTS_DIR}/${TASK_NUM}-${TASK_NAME}"
    CUR_SAVED="${OUTPUT_DIR}/saved_weights"
    ARRIVED_TASKS=("${TASK_ORDER[@]:0:$((TASK_ID + 1))}")
    ARRIVAL_PREFIX=$(IFS=','; echo "${ARRIVED_TASKS[*]}")

    # Accumulate previous_lora BEFORE the (optional) skip, so later rounds stay correct.
    PREV_LORA_FOR_THIS_ROUND="${PREVIOUS_LORA_PATHS}"
    if [[ -z "${PREVIOUS_LORA_PATHS}" ]]; then
        PREVIOUS_LORA_PATHS="${CUR_SAVED}"
    else
        PREVIOUS_LORA_PATHS="${PREVIOUS_LORA_PATHS},${CUR_SAVED}"
    fi

    if [[ -n "${EVAL_ROUND}" && "${EVAL_ROUND}" -ne "${TASK_ID}" ]]; then
        continue
    fi

    if [[ "${DRY_RUN}" -ne 1 && ! -d "${CUR_SAVED}" ]]; then
        log "[EVAL] Round ${TASK_ID}: missing ${CUR_SAVED}; skipping"
        continue
    fi
    if [[ "${REQUIRE_STRICT_CAUSAL}" -eq 1 && "${DRY_RUN}" -ne 1 ]] && ! causal_checkpoint_complete "${CUR_SAVED}" "${ARRIVAL_PREFIX}"; then
        echo "[ERROR] Refusing to evaluate non-strict checkpoint: ${CUR_SAVED}" >&2
        echo "[ERROR] Evaluate a fresh strict-causal training run instead." >&2
        exit 2
    fi

    TASK_EVAL_BATCH=$(task_override "${PER_DEVICE_EVAL_BATCH_SIZE_BY_TASK}" "${TASK_NAME}" "${PER_DEVICE_EVAL_BATCH_SIZE}")

    log ""
    log "--------------------------------------------------"
    log "[EVAL] Round ${TASK_ID} (${TASK_NUM}/${NUM_TASKS}): seen 1..${TASK_NUM}, current=${TASK_NAME}"
    log "--------------------------------------------------"

    EVAL_CMD=(
        deepspeed
        --num_gpus="${NUM_GPUS}"
        --master_port "$((29800 + TASK_ID))"
        "${REPO_ROOT}/entrypoints/run_sepia_trace_llama_cl.py"
        --predict_only
        --checkpoint_dir "${CUR_SAVED}"
        --skip_existing_predictions
        --prediction_dir "${PREDICTIONS_DIR}"
        --eval_split "${EVAL_SPLIT}"
        --order "${ORDER_KEY}"
        # The outer evaluator owns the benchmark schedule, but this process
        # must see only the experts that had arrived at this round.  Prediction
        # does not need future task names to reconstruct the prefix model.
        --task_order "${ARRIVAL_PREFIX}"
        --model_name_or_path "${MODEL_NAME_OR_PATH}"
        --data_dir "${TRACE_DATA_DIR}"
        --output_dir "${OUTPUT_DIR}"
        --cur_task_id "${TASK_ID}"
        --lora_r "${LORA_R}"
        --lora_alpha "${LORA_ALPHA}"
        --lora_dropout "${LORA_DROPOUT}"
        --lora_target_layer_start "${LORA_TARGET_LAYER_START}"
        --lora_target_layer_end "${LORA_TARGET_LAYER_END}"
        --tokenizer_truncation_side "${TOKENIZER_TRUNCATION_SIDE}"
        --per_device_eval_batch_size "${TASK_EVAL_BATCH}"
        --max_source_length "${MAX_SOURCE_LENGTH}"
        --max_target_length "${MAX_TARGET_LENGTH}"
        --max_new_tokens "${MAX_NEW_TOKENS}"
        --router_type "${ROUTER_TYPE}"
        --srt_shrinkage "${SRT_SHRINKAGE}"
        --srt_profile "${SRT_PROFILE}"
        --srt_K_components "${SRT_K_COMPONENTS}"
        --topology_k "${TOPOLOGY_K}"
        --energy_hidden "${ENERGY_HIDDEN}"
        --use_srt_router
        --bf16
        --deepspeed "${DS_CONFIG}"
        --logging_steps 10
        --seed "${SEED}"
    )
    [[ "${TRAIN_LORA_ONLY}" -eq 1 ]] && EVAL_CMD+=(--train_lora_only)
    [[ "${TOKENIZER_USE_FAST}" -eq 1 ]] && EVAL_CMD+=(--tokenizer_use_fast)
    if [[ "${ORACLE_CURRENT_TASK_ONLY}" -eq 1 ]]; then
        EVAL_CMD+=(--eval_current_task_only_after_train)
    fi
    if [[ "${TIL_DEGRADATION}" -eq 1 ]]; then
        EVAL_CMD+=(--til_degradation)
    else
        EVAL_CMD+=(--no_til_degradation)
    fi
    [[ ${#AUTH_ARGS[@]} -gt 0 ]] && EVAL_CMD+=("${AUTH_ARGS[@]}")
    [[ -n "${PREV_LORA_FOR_THIS_ROUND}" ]] && EVAL_CMD+=(--previous_lora_path "${PREV_LORA_FOR_THIS_ROUND}")
    [[ -n "${MAX_EVAL_SAMPLES}" ]] && EVAL_CMD+=(--max_eval_samples "${MAX_EVAL_SAMPLES}")

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '%q ' "${EVAL_CMD[@]}"; printf '\n'
    else
        "${EVAL_CMD[@]}" 2>&1 | tee "${OUTPUT_DIR}/predict_only.log"
    fi
done

if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "Dry run complete."
    exit 0
fi

# ── Final OP/BWT summary ──────────────────────────────────────────────────────
log "=================================================="
log "Computing TRACE summary ..."
if [[ "${ORACLE_CURRENT_TASK_ONLY}" -eq 1 ]]; then
    SUMMARY_PATH="${LOG_DIR}/${RUN_NAME}/trace_oracle_summary.json"
else
    SUMMARY_PATH="${LOG_DIR}/${RUN_NAME}/trace_summary.json"
fi
if ! "${PYTHON_BIN}" "${REPO_ROOT}/entrypoints/run_sepia_trace_llama_cl.py" \
    --score_only \
    --order "${ORDER_KEY}" \
    --task_order "${TASK_ORDER_STR}" \
    --prediction_dir "${PREDICTIONS_DIR}" \
    --score_output "${SUMMARY_PATH}"; then
    echo "[ERROR] final scoring failed - check ${PREDICTIONS_DIR}/results-*.json" >&2
    exit 1
fi

if [[ "${ORACLE_CURRENT_TASK_ONLY}" -eq 1 && -f "${SUMMARY_PATH}" ]]; then
    "${PYTHON_BIN}" - "${SUMMARY_PATH}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
diag = [float(x) for x in data.get("diagonal_scores", [])]
data["oracle_AP"] = sum(diag) / len(diag) if diag else 0.0
path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[ORACLE] AP={data['oracle_AP']:.4f}")
PY
fi

log "Done. Summary: ${SUMMARY_PATH}"

# Finish with a compact block that can be copied directly from a Kaggle cell.
# SuperNI uses AP/FT; TRACE keeps its protocol-native OP/BWT reporting.
if [[ -f "${SUMMARY_PATH}" ]]; then
    "${PYTHON_BIN}" - "${SUMMARY_PATH}" "${ORDER_KEY}" "${SEED}" "${RUN_NAME}" <<'PY'
import json
import sys

path, order, seed, run_name = sys.argv[1:]
r = json.load(open(path, encoding="utf-8"))
is_superni = order.startswith("superni")
benchmark = "SuperNI" if is_superni else "TRACE"
payload = {
    "benchmark": benchmark,
    "order": order,
    "seed": int(seed),
    "run_name": run_name,
    "completed": bool(r.get("completed", False)),
}
print("===== FINAL_RESULTS =====")
print(
    f"benchmark={benchmark} order={order} seed={seed} "
    f"completed={str(payload['completed']).lower()}"
)
if is_superni:
    payload.update(AP=float(r["OP"]), FT=float(r["FT"]), BWT=float(r["BWT"]))
    print(f"AP={payload['AP']:.6f} FT={payload['FT']:.6f} BWT={payload['BWT']:.6f}")
else:
    payload.update(
        OP=float(r["OP"]),
        BWT=float(r["BWT"]),
        BWT_paper=float(r["BWT_paper"]),
    )
    print(
        f"OP={payload['OP']:.6f} BWT={payload['BWT']:.6f} "
        f"BWT_paper={payload['BWT_paper']:.6f}"
    )
print("FINAL_RESULTS_JSON=" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
print("===== END_FINAL_RESULTS =====")
PY
else
    echo "[ERROR] final scoring artifact missing: ${SUMMARY_PATH}" >&2
    exit 1
fi
