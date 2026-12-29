#!/bin/bash
# =============================================================================
# TRACE continual learning for sepia/TIL.
#
# Data layout must follow TRACE/SEEKR:
#   <trace_data_dir>/C-STANCE/train.json
#   <trace_data_dir>/C-STANCE/eval.json
#   <trace_data_dir>/C-STANCE/test.json
#   ...
#
# Typical usage:
#   bash scripts/run_sepia_trace_llama_cl.sh --order order1 --data_dir /path/to/TRACE-Benchmark/LLM-CL-Benchmark_Reasoning
#   bash scripts/run_sepia_trace_llama_cl.sh --config configs/trace_seekr_llama_defaults.env --order order2 --data_dir /path/to/data
#
# Backward compatible shorthand:
#   bash scripts/run_sepia_trace_llama_cl.sh order1 --data_dir /path/to/data
# =============================================================================

set -euo pipefail

export WANDB_MODE=${WANDB_MODE:-offline}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONTINUAL_DIR="$(cd "${REPO_ROOT}/../.." && pwd)"
DEFAULT_CONFIG="${REPO_ROOT}/configs/trace_sigroute_strict_defaults.env"

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

usage() {
    cat <<EOF
Usage:
  bash ${0##*/} [order1|order2] --data_dir PATH [options]
  bash ${0##*/} --order order1 --data_dir PATH --config PATH [options]

Required unless TRACE_DATA_DIR is set in config/env:
  --data_dir PATH              TRACE/SEEKR processed data folder.

Core options:
  --order NAME                 TRACE order: order1/tracer1 or order2/tracer2.
  --config PATH                Bash env config file. Default: ${DEFAULT_CONFIG}
  --model PATH_OR_ID           HF model path/id. Default: meta-llama/Llama-2-7b-chat-hf
  --num_gpus N                 Number of GPUs for deepspeed. Default: 1
  --log_dir PATH               Run log/output root.
  --run_name NAME              Run name under log_dir.
  --seed N                     Training/evaluation seed; included in strict manifest.

Common hyperparameters overrideable by CLI or config:
  --lora_r N
  --lora_alpha N
  --per_device_train_batch_size N
  --per_device_eval_batch_size N
  --gradient_accumulation_steps N
  --per_device_train_batch_size_by_task CSV
  --per_device_eval_batch_size_by_task CSV
  --gradient_accumulation_steps_by_task CSV
  --learning_rate FLOAT
  --lr_scheduler_type NAME
  --num_train_epochs FLOAT     Use one epoch value for every task; otherwise order epochs are used.
  --eval_every_epochs FLOAT    Dev eval frequency in epochs. Default: 1.
  --max_source_length N
  --max_target_length N
  --max_new_tokens N
  --eval_split test|dev        Split used by the separate eval phase.
  --srt_K_components N
  --srt_shrinkage NAME        ss_diag for T-BDPEN; ridge/lw for legacy SEPIA.
  --topology_k N
  --energy_hidden N
  --residual_lr FLOAT
  --residual_epochs N
  --eta_boundary FLOAT
  --n_confident N
  --n_boundary N
  --tbdpen_dr_eta FLOAT
  --tbdpen_dr_tau_g FLOAT
  --tbdpen_dr_kappa_floor FLOAT
  --phase train|eval|all        train saves/resumes strict checkpoints only;
                                eval evaluates those checkpoints without training.
  --smart_resume|--no_smart_resume
                                Reuse only completed, manifest-validated checkpoints.
  --skip_continual_predict_after_train
                              Train/save each task normally, but do not run test
                              continual prediction after each task.
  --eval_current_task_only_after_train
                              After each task, test only that current task instead
                              of all seen tasks.
  --oracle_current_task_only  Pure eval: bypass routing and evaluate each task's own expert.
Unknown flags are forwarded to run_sepia_trace_llama_cl.py.
Smart resume is enabled by default: completed task checkpoints are skipped,
incomplete prediction rounds are resumed with predict-only, and interrupted
training restarts from the latest completed task checkpoint.

For TRACE, a precomputed frozen embedding store is allowed by default. The
strict worker still reads only embeddings/<current-task>/train.npz; old-task
geometry comes exclusively from the prior router checkpoint. Set
SIGROUTE_REQUIRE_ARRIVAL_CACHE=1 to reject future task cache directories for
the strongest arrival-only audit.
EOF
}

CONFIG_PATH=""
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
        --config)
            if (( i + 1 >= ${#ARGS[@]} )); then
                echo "[ERROR] --config requires a path" >&2
                exit 1
            fi
            CONFIG_PATH="${ARGS[$((i + 1))]}"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
    esac
done

if [[ -z "${CONFIG_PATH}" && -f "${DEFAULT_CONFIG}" ]]; then
    CONFIG_PATH="${DEFAULT_CONFIG}"
fi
if [[ -n "${CONFIG_PATH}" ]]; then
    if [[ ! -f "${CONFIG_PATH}" ]]; then
        echo "[ERROR] Config file not found: ${CONFIG_PATH}" >&2
        exit 1
    fi
    # shellcheck source=/dev/null
    source "${CONFIG_PATH}"
fi

: "${PYTHON_BIN:=python}"
: "${MODEL_NAME_OR_PATH:=meta-llama/Llama-2-7b-chat-hf}"
: "${ORDER:=order1}"
# Refactor leftover: TRACE-Benchmark now ships inside the repo at
# <root>/data/TRACE-Benchmark; CONTINUAL_DIR (<root>/../..) resolves outside it.
: "${TRACE_DATA_DIR:=${REPO_ROOT}/data/TRACE-Benchmark/LLM-CL-Benchmark_Reasoning}"
# Refactor leftover: the shipped DeepSpeed config lives in <root>/configs.
: "${DS_CONFIG:=${REPO_ROOT}/configs/ds_configs/stage2.config}"
# Refactor leftover: run root moved to <root>/outputs/logs_and_outputs. LOG_DIR
# is the WRITE root for outputs/, predictions/ and embeddings/ below, and
# run_sepia_trace_llama_eval.sh reads the same runs back from it.
: "${LOG_DIR:=${REPO_ROOT}/outputs/logs_and_outputs}"
: "${RUN_NAME:=}"
: "${TURN:=}"

: "${NUM_GPUS:=1}"
: "${LORA_R:=8}"
: "${LORA_ALPHA:=32}"
: "${LORA_DROPOUT:=0.10}"
: "${LORA_TARGET_LAYER_START:=4}"
: "${LORA_TARGET_LAYER_END:=32}"
: "${TRAIN_LORA_ONLY:=1}"
: "${TOKENIZER_USE_FAST:=1}"
: "${TOKENIZER_TRUNCATION_SIDE:=left}"
: "${GRADIENT_CHECKPOINTING:=0}"
export SEPIA_TOKENIZER_USE_FAST="${TOKENIZER_USE_FAST}"
: "${PER_DEVICE_TRAIN_BATCH_SIZE:=8}"
: "${PER_DEVICE_EVAL_BATCH_SIZE:=16}"
: "${GRADIENT_ACCUMULATION_STEPS:=1}"
# Per-task micro-batch overrides.  The collator pads dynamically to the longest
# sample in the batch and attention runs in eager mode, so peak memory carries an
# s^2 term: a batch that happens to contain one max-length sample costs several
# times the median batch of the same task.  The five Long Sequence tasks listed
# below are the ones whose train split reaches the 1024-token source cap
# (boolq, imdb, yelp, multirc, yahoo); at batch 8 their worst-case batch needs
# ~104 GB on a 7B model and OOMs.  Every override keeps
# per_device_train_batch_size x gradient_accumulation_steps constant, so the
# effective batch and the number of optimizer steps are unchanged.
: "${PER_DEVICE_TRAIN_BATCH_SIZE_BY_TASK:=MeetingBank=1,Py150=2,20Minuten=2,boolq=4,imdb=4,yelp=4,multirc=4,yahoo=4,dbpedia=4,agnews=4}"
: "${PER_DEVICE_EVAL_BATCH_SIZE_BY_TASK:=MeetingBank=2,Py150=4,20Minuten=4}"
: "${GRADIENT_ACCUMULATION_STEPS_BY_TASK:=MeetingBank=8,Py150=4,20Minuten=4,boolq=2,imdb=2,yelp=2,multirc=2,yahoo=2,dbpedia=2,agnews=2}"
: "${LEARNING_RATE:=1e-5}"
: "${WEIGHT_DECAY:=0.0}"
: "${LR_SCHEDULER_TYPE:=cosine}"
: "${NUM_TRAIN_EPOCHS:=}"
: "${EVAL_EVERY_EPOCHS:=1}"
: "${WARMUP_STEPS:=0}"
: "${TRACE_EARLY_STOPPING_PATIENCE:=2}"
: "${TRACE_EARLY_STOPPING_MIN_DELTA:=0.05}"
: "${TRACE_EVAL_START_EPOCH_BY_TASK:=ScienceQA=7}"
: "${SEED:=1234}"
: "${MAX_SOURCE_LENGTH:=1024}"
: "${MAX_TARGET_LENGTH:=512}"
: "${MAX_NEW_TOKENS:=512}"
: "${MAX_TRAIN_SAMPLES:=}"
: "${MAX_EVAL_SAMPLES:=}"
: "${EVAL_SPLIT:=test}"
: "${SKIP_CONTINUAL_PREDICT_AFTER_TRAIN:=0}"
: "${EVAL_CURRENT_TASK_ONLY_AFTER_TRAIN:=0}"
: "${ORACLE_CURRENT_TASK_ONLY:=0}"
: "${PHASE:=all}"   # extract | train | eval | all (default: full pipeline)

: "${ORDER1_EPOCHS_CSV:=5,5,5,5,5,5,10,5}"
: "${ORDER2_EPOCHS_CSV:=10,10,10,5,5,5,5,5}"
: "${SUPERNI_ORDER1_EPOCHS_CSV:=5,5,5,5,5,5,5,5,5,5,5,5,5,5,5}"
: "${SUPERNI_ORDER2_EPOCHS_CSV:=5,5,5,5,5,5,5,5,5,5,5,5,5,5,5}"
: "${LONG_ORDER3_EPOCHS_CSV:=10,10,10,10,10,10,10,10,10,10,10,10,10,10,10}"
: "${LONG_ORDER4_EPOCHS_CSV:=10,10,10,10,10,10,10,10,10,10,10,10,10,10,10}"

: "${SRT_SHRINKAGE:=ss_diag}"
: "${SRT_PROFILE:=runtime_llama}"
: "${SRT_MAX_SOURCE_LENGTH:=4096}"
: "${SRT_MAX_EMB_SAMPLES:=2000}"
: "${SRT_K_COMPONENTS:=5}"   # K_max of main.tex:229; one global budget
: "${RESIDUAL_LR:=1e-3}"
: "${RESIDUAL_EPOCHS:=5}"
: "${LAMBDA_ANCHOR:=0.5}"
: "${ETA_BOUNDARY:=0.5}"
: "${N_CONFIDENT:=50}"
: "${N_BOUNDARY:=100}"
: "${ROUTER_TYPE:=tbdpen}"
: "${USE_AUTH_TOKEN_FLAG:=--use_auth_token}"
: "${DRY_RUN:=0}"
: "${SMART_RESUME:=1}"

# ── Signature-only expert geometry + directed reclaimability ────────────────
: "${EXTRACT_EMBEDDINGS:=0}"
: "${EMBEDDING_DIR:=}"
: "${TIL_DEGRADATION:=0}"   # main.tex:229 describes no K_t=1 collapse
: "${TOPOLOGY_K:=4}"
: "${ENERGY_HIDDEN:=128}"
: "${TBDPEN_EXPERT_OPT:=0}"
: "${TBDPEN_EXPERT_GEOMETRY_TASKS:=}"
: "${SIGROUTE_STRICT_CAUSAL:=1}"
# A full TRACE feature cache is a compute optimization, not router state.  The
# worker is still restricted to the current task file; see
# ensure_arrival_embeddings below.  Arrival-only mode remains available for a
# stricter protocol audit.
: "${TRACE_REUSE_PRECOMPUTED_EMBEDDINGS:=1}"
: "${SIGROUTE_REQUIRE_ARRIVAL_CACHE:=0}"
: "${SIGROUTE_REJECT_PROMPT_CACHE:=1}"
: "${SIGROUTE_REJECT_LABEL_CACHE:=1}"
: "${TBDPEN_DR:=0}"
: "${TBDPEN_DR_ETA:=0.5}"
: "${TBDPEN_DR_TAU_G:=0.8}"   # teacher admissibility; 0.0 admits every previous task
: "${TBDPEN_DR_KAPPA_FLOOR:=0.0}"
: "${TBDPEN_RARITY_GAMMA:=0.6}"
: "${TBDPEN_BOUNDARY_LAMBDA:=1.0}"
: "${TBDPEN_WEIGHT_MAX:=3.0}"
: "${TBDPEN_WEIGHT_STRENGTH:=0.5}"
: "${TBDPEN_NORMALIZE_WEIGHTS:=1}"
: "${TBDPEN_ALPHA_MAX:=0.5}"
: "${TBDPEN_LABEL_SMOOTHING:=0.05}"
: "${TBDPEN_KL_BETA:=0.03}"
: "${TBDPEN_LORA_PLUS_LR_A:=}"
: "${TBDPEN_LORA_PLUS_LR_B:=}"
: "${TBDPEN_NO_NOISE:=1}"
: "${TBDPEN_NO_KL:=1}"
: "${EMB_BATCH_SIZE:=16}"

resolve_ds_config() {
    if [[ -f "${DS_CONFIG}" ]]; then
        return 0
    fi

    local candidates=(
        "${REPO_ROOT}/configs/ds_configs/stage2.config"
        "${REPO_ROOT}/gainlora/configs/ds_configs/stage2.config"
        "${CONTINUAL_DIR}/new_gainlora/configs/ds_configs/stage2.config"
        "${CONTINUAL_DIR}/root_gainlora/configs/ds_configs/stage2.config"
        "${CONTINUAL_DIR}/origin_gainlora/configs/ds_configs/stage2.config"
        "${CONTINUAL_DIR}/code_srt_sgwi_v1/configs/ds_configs/stage2.config"
        "${CONTINUAL_DIR}/sepia/new_gainlora/configs/ds_configs/stage2.config"
        "${REPO_ROOT}/../../new_gainlora/configs/ds_configs/stage2.config"
        "${REPO_ROOT}/../../root_gainlora/configs/ds_configs/stage2.config"
        "${REPO_ROOT}/../../origin_gainlora/configs/ds_configs/stage2.config"
    )

    local candidate
    for candidate in "${candidates[@]}"; do
        if [[ -f "${candidate}" ]]; then
            DS_CONFIG="${candidate}"
            return 0
        fi
    done

    echo "[ERROR] DeepSpeed config not found." >&2
    echo "Current DS_CONFIG: ${DS_CONFIG}" >&2
    echo "Pass explicit path with --ds_config /abs/path/to/stage2.config" >&2
    echo "Checked candidates:" >&2
    for candidate in "${candidates[@]}"; do
        echo "  - ${candidate}" >&2
    done
    exit 1
}

EXTRA_ARGS=()
POSITIONAL_ORDER_SEEN=0
ROUTER_TYPE_CLI_SET=0
SRT_SHRINKAGE_CLI_SET=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            shift 2
            ;;
        --order)
            ORDER="$2"
            shift 2
            ;;
        --data_dir|--trace_data_dir|--trace-data-dir)
            TRACE_DATA_DIR="$2"
            shift 2
            ;;
        --model|--model_name_or_path)
            MODEL_NAME_OR_PATH="$2"
            shift 2
            ;;
        --num_gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --log_dir)
            LOG_DIR="$2"
            shift 2
            ;;
        --run_name)
            RUN_NAME="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --turn)
            TURN="$2"
            shift 2
            ;;
        --phase)
            PHASE="$2"
            shift 2
            ;;
        --smart_resume)
            SMART_RESUME=1
            shift
            ;;
        --no_smart_resume)
            SMART_RESUME=0
            shift
            ;;
        --lora_r)
            LORA_R="$2"
            shift 2
            ;;
        --lora_alpha)
            LORA_ALPHA="$2"
            shift 2
            ;;
        --lora_dropout)
            LORA_DROPOUT="$2"
            shift 2
            ;;
        --per_device_train_batch_size|--train_batch_size|--batch_size)
            PER_DEVICE_TRAIN_BATCH_SIZE="$2"
            shift 2
            ;;
        --per_device_eval_batch_size|--eval_batch_size)
            PER_DEVICE_EVAL_BATCH_SIZE="$2"
            shift 2
            ;;
        --gradient_accumulation_steps)
            GRADIENT_ACCUMULATION_STEPS="$2"
            shift 2
            ;;
        --per_device_train_batch_size_by_task|--train_batch_size_by_task)
            PER_DEVICE_TRAIN_BATCH_SIZE_BY_TASK="$2"
            shift 2
            ;;
        --per_device_eval_batch_size_by_task|--eval_batch_size_by_task)
            PER_DEVICE_EVAL_BATCH_SIZE_BY_TASK="$2"
            shift 2
            ;;
        --gradient_accumulation_steps_by_task)
            GRADIENT_ACCUMULATION_STEPS_BY_TASK="$2"
            shift 2
            ;;
        --learning_rate|--lr)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --weight_decay)
            WEIGHT_DECAY="$2"
            shift 2
            ;;
        --lr_scheduler_type)
            LR_SCHEDULER_TYPE="$2"
            shift 2
            ;;
        --num_train_epochs|--epochs)
            NUM_TRAIN_EPOCHS="$2"
            shift 2
            ;;
        --eval_every_epochs)
            EVAL_EVERY_EPOCHS="$2"
            shift 2
            ;;
        --warmup_steps|--num_warmup_steps)
            WARMUP_STEPS="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --max_source_length|--max_prompt_len)
            MAX_SOURCE_LENGTH="$2"
            shift 2
            ;;
        --max_target_length|--max_ans_len)
            MAX_TARGET_LENGTH="$2"
            shift 2
            ;;
        --max_new_tokens)
            MAX_NEW_TOKENS="$2"
            shift 2
            ;;
        --max_train_samples)
            MAX_TRAIN_SAMPLES="$2"
            shift 2
            ;;
        --max_eval_samples)
            MAX_EVAL_SAMPLES="$2"
            shift 2
            ;;
        --eval_split)
            EVAL_SPLIT="$2"
            shift 2
            ;;
        --srt_K_components)
            SRT_K_COMPONENTS="$2"
            shift 2
            ;;
        --srt_shrinkage)
            SRT_SHRINKAGE="$2"
            SRT_SHRINKAGE_CLI_SET=1
            shift 2
            ;;
        --topology_k)
            TOPOLOGY_K="$2"
            shift 2
            ;;
        --energy_hidden)
            ENERGY_HIDDEN="$2"
            shift 2
            ;;
        --residual_lr)
            RESIDUAL_LR="$2"
            shift 2
            ;;
        --residual_epochs)
            RESIDUAL_EPOCHS="$2"
            shift 2
            ;;
        --eta_boundary)
            ETA_BOUNDARY="$2"
            shift 2
            ;;
        --n_confident)
            N_CONFIDENT="$2"
            shift 2
            ;;
        --n_boundary)
            N_BOUNDARY="$2"
            shift 2
            ;;
        --tbdpen_dr_eta)
            TBDPEN_DR_ETA="$2"
            shift 2
            ;;
        --tbdpen_dr_tau_g)
            TBDPEN_DR_TAU_G="$2"
            shift 2
            ;;
        --tbdpen_dr_kappa_floor)
            TBDPEN_DR_KAPPA_FLOOR="$2"
            shift 2
            ;;
        --deepspeed_config|--ds_config)
            DS_CONFIG="$2"
            shift 2
            ;;
        --router_type)
            ROUTER_TYPE="$2"
            ROUTER_TYPE_CLI_SET=1
            shift 2
            ;;
        --use_auth_token)
            USE_AUTH_TOKEN_FLAG="--use_auth_token"
            shift
            ;;
        --no_auth_token)
            USE_AUTH_TOKEN_FLAG=""
            shift
            ;;
        --dry_run)
            DRY_RUN=1
            shift
            ;;
        --skip_continual_predict_after_train)
            SKIP_CONTINUAL_PREDICT_AFTER_TRAIN=1
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --eval_current_task_only_after_train)
            EVAL_CURRENT_TASK_ONLY_AFTER_TRAIN=1
            EXTRA_ARGS+=("$1")
            shift
            ;;
        --oracle_current_task_only)
            ORACLE_CURRENT_TASK_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        --*)
            EXTRA_ARGS+=("$1")
            shift
            if [[ $# -gt 0 && "$1" != --* ]]; then
                EXTRA_ARGS+=("$1")
                shift
            fi
            ;;
        *)
            if [[ "${POSITIONAL_ORDER_SEEN}" -eq 0 ]]; then
                ORDER="$1"
                POSITIONAL_ORDER_SEEN=1
            else
                EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

if [[ "${ROUTER_TYPE}" == "sepia" && "${SRT_SHRINKAGE}" == "ss_diag" ]]; then
    if [[ "${ROUTER_TYPE_CLI_SET}" -eq 1 && "${SRT_SHRINKAGE_CLI_SET}" -eq 0 ]]; then
        # The default strict config is T-BDPEN/ss_diag. Preserve the historical
        # SEPIA behavior when only the shared router selector is overridden.
        SRT_SHRINKAGE="ridge"
        log "[router] --router_type sepia selected; defaulting shrinkage to ridge"
    else
        echo "[ERROR] ss_diag is implemented only by T-BDPEN; use ridge with router_type=sepia" >&2
        exit 2
    fi
fi

case "${ORDER}" in
    order1|orderl|trace|trace1|tracer1|canonical|standard)
        ORDER_KEY="order1"
        TASK_ORDER=(
            "C-STANCE"
            "FOMC"
            "MeetingBank"
            "Py150"
            "ScienceQA"
            "NumGLUE-cm"
            "NumGLUE-ds"
            "20Minuten"
        )
        DEFAULT_EPOCHS_CSV="${ORDER1_EPOCHS_CSV}"
        ;;
    order2|trace2|tracer2)
        ORDER_KEY="order2"
        TASK_ORDER=(
            "NumGLUE-cm"
            "NumGLUE-ds"
            "FOMC"
            "20Minuten"
            "C-STANCE"
            "Py150"
            "MeetingBank"
            "ScienceQA"
        )
        DEFAULT_EPOCHS_CSV="${ORDER2_EPOCHS_CSV}"
        ;;
    superni_order1|superni1|sni1|sni_order1)
        ORDER_KEY="superni_order1"
        TASK_ORDER=(
            "task1572_samsum_summary"
            "task363_sst2_polarity_classification"
            "task1290_xsum_summarization"
            "task181_outcome_extraction"
            "task002_quoref_answer_generation"
            "task1510_evalution_relation_extraction"
            "task639_multi_woz_user_utterance_generation"
            "task1729_personachat_generate_next"
            "task073_commonsenseqa_answer_generation"
            "task1590_diplomacy_text_generation"
            "task748_glucose_reverse_cause_event_detection"
            "task511_reddit_tifu_long_text_summarization"
            "task591_sciq_answer_generation"
            "task1687_sentiment140_classification"
            "task875_emotion_classification"
        )
        DEFAULT_EPOCHS_CSV="${SUPERNI_ORDER1_EPOCHS_CSV}"
        ;;
    superni_order2|superni2|sni2|sni_order2)
        ORDER_KEY="superni_order2"
        TASK_ORDER=(
            "task748_glucose_reverse_cause_event_detection"
            "task073_commonsenseqa_answer_generation"
            "task1590_diplomacy_text_generation"
            "task639_multi_woz_user_utterance_generation"
            "task1572_samsum_summary"
            "task1687_sentiment140_classification"
            "task591_sciq_answer_generation"
            "task363_sst2_polarity_classification"
            "task1510_evalution_relation_extraction"
            "task1729_personachat_generate_next"
            "task181_outcome_extraction"
            "task511_reddit_tifu_long_text_summarization"
            "task002_quoref_answer_generation"
            "task1290_xsum_summarization"
            "task875_emotion_classification"
        )
        DEFAULT_EPOCHS_CSV="${SUPERNI_ORDER2_EPOCHS_CSV}"
        ;;
    long_order3|lo3|long3)
        ORDER_KEY="long_order3"
        TASK_ORDER=(
            "yelp"
            "amazon"
            "mnli"
            "cb"
            "copa"
            "qqp"
            "rte"
            "imdb"
            "sst2"
            "dbpedia"
            "agnews"
            "yahoo"
            "multirc"
            "boolq"
            "wic"
        )
        DEFAULT_EPOCHS_CSV="${LONG_ORDER3_EPOCHS_CSV}"
        ;;
    long_order4|lo4|long4)
        ORDER_KEY="long_order4"
        TASK_ORDER=(
            "mnli"
            "cb"
            "wic"
            "copa"
            "qqp"
            "boolq"
            "rte"
            "imdb"
            "yelp"
            "amazon"
            "sst2"
            "dbpedia"
            "agnews"
            "multirc"
            "yahoo"
        )
        DEFAULT_EPOCHS_CSV="${LONG_ORDER4_EPOCHS_CSV}"
        ;;
    *)
        echo "[ERROR] Unknown order: ${ORDER}" >&2
        echo "TRACE: order1, tracer1, trace1, canonical, order2, tracer2, trace2" >&2
        echo "SuperNI: superni_order1, superni_order2" >&2
        exit 1
        ;;
esac

IFS=',' read -r -a DEFAULT_EPOCHS <<< "${DEFAULT_EPOCHS_CSV}"
NUM_TASKS=${#TASK_ORDER[@]}
if [[ "${#DEFAULT_EPOCHS[@]}" -ne "${NUM_TASKS}" ]]; then
    echo "[ERROR] Epoch list length (${#DEFAULT_EPOCHS[@]}) does not match task count (${NUM_TASKS})" >&2
    echo "Epochs CSV: ${DEFAULT_EPOCHS_CSV}" >&2
    exit 1
fi

if [[ -z "${RUN_NAME}" ]]; then
    RUN_NAME="sepia_trace_${ORDER_KEY}_llama"
fi

# --turn N: multi-run averaging. Same seed, but GPU non-determinism makes each run
# differ; tag this run so the 3 runs write to distinct dirs (no overwrite / no
# smart-resume reuse) and you can average their final OP. No --turn → unchanged.
if [[ -n "${TURN}" ]]; then
    RUN_NAME="${RUN_NAME}_turn${TURN}"
fi

TASK_ORDER_STR=$(IFS=','; echo "${TASK_ORDER[*]}")
OUTPUTS_DIR="${LOG_DIR}/${RUN_NAME}/outputs"
PREDICTIONS_DIR="${LOG_DIR}/${RUN_NAME}/predictions"

# Resolve embedding dir now that RUN_NAME is known.
if [[ -z "${EMBEDDING_DIR}" ]]; then
    EMBEDDING_DIR="${LOG_DIR}/${RUN_NAME}/embeddings"
fi
if [[ "${TBDPEN_EXPERT_OPT}" -eq 1 ]]; then
    # Expert-side SigRoute is only defined for the causal prefix.  Do not leave
    # an opt-out here: a caller-supplied global geometry list could silently
    # recreate the legacy TRACE leak.  A frozen TRACE cache is allowed below,
    # but the worker still opens only its current-task file.
    if [[ "${SIGROUTE_STRICT_CAUSAL}" -ne 1 ]]; then
        echo "[ERROR] TBDPEN_EXPERT_OPT=1 requires SIGROUTE_STRICT_CAUSAL=1." >&2
        echo "[ERROR] Paper TRACE runs always use a causal current-task embedding read." >&2
        exit 2
    fi
    if [[ -n "${TBDPEN_EXPERT_GEOMETRY_TASKS}" ]]; then
        echo "[ERROR] Do not set TBDPEN_EXPERT_GEOMETRY_TASKS for an expert-optimized run." >&2
        echo "[ERROR] The runner constructs the exact causal prefix for each task." >&2
        exit 2
    fi
fi
if [[ "${TBDPEN_DR}" -eq 1 && "${TBDPEN_EXPERT_OPT}" -ne 1 ]]; then
    echo "[ERROR] TBDPEN_DR=1 requires TBDPEN_EXPERT_OPT=1." >&2
    exit 2
fi
if [[ -z "${TBDPEN_LORA_PLUS_LR_A}" ]]; then
    TBDPEN_LORA_PLUS_LR_A="${LEARNING_RATE}"
fi
if [[ -z "${TBDPEN_LORA_PLUS_LR_B}" ]]; then
    # LoRA+ uses eta_B = 8 eta_A. Preserve an explicit config value when one is
    # supplied, but never pass an empty string to argparse for a strict run.
    TBDPEN_LORA_PLUS_LR_B="$("${PYTHON_BIN}" -c 'import sys; print(8.0 * float(sys.argv[1]))' "${TBDPEN_LORA_PLUS_LR_A}")"
fi

is_trace_order() {
    [[ "${ORDER_KEY}" == "order1" || "${ORDER_KEY}" == "order2" ]]
}

precomputed_trace_cache_allowed() {
    is_trace_order \
        && [[ "${TRACE_REUSE_PRECOMPUTED_EMBEDDINGS}" -eq 1 ]] \
        && [[ "${SIGROUTE_REQUIRE_ARRIVAL_CACHE}" -eq 0 ]]
}

for cache_flag in TRACE_REUSE_PRECOMPUTED_EMBEDDINGS SIGROUTE_REQUIRE_ARRIVAL_CACHE SIGROUTE_REJECT_PROMPT_CACHE SIGROUTE_REJECT_LABEL_CACHE; do
    case "${!cache_flag}" in
        0|1) ;;
        *)
            echo "[ERROR] ${cache_flag} must be 0 or 1, got '${!cache_flag}'" >&2
            exit 2
            ;;
    esac
done

case "${PHASE}" in
    extract|train|eval|all) ;;
    *)
        echo "[ERROR] --phase/PHASE must be extract, train, eval, or all; got '${PHASE}'" >&2
        exit 2
        ;;
esac

compute_causal_run_contract() {
    # A resume must not silently combine a causal prefix trained under one
    # backbone/router/optimization setup with later tasks from another setup.
    # Keep this stream-level fingerprint independent of the cache path itself:
    # cache contents are checked separately by encoder metadata and sample IDs.
    local extra_args_joined
    extra_args_joined=$(IFS=$'\037'; printf '%s' "${EXTRA_ARGS[*]-}")
    "${PYTHON_BIN}" - \
        "order=${ORDER_KEY}" \
        "task_order=${TASK_ORDER_STR}" \
        "model=${MODEL_NAME_OR_PATH}" \
        "data=${TRACE_DATA_DIR}" \
        "config_path=${CONFIG_PATH:-}" \
        "ds_config=${DS_CONFIG}" \
        "num_gpus=${NUM_GPUS}" \
        "epochs=${DEFAULT_EPOCHS_CSV}" \
        "num_train_epochs_override=${NUM_TRAIN_EPOCHS}" \
        "eval_every_epochs=${EVAL_EVERY_EPOCHS}" \
        "early_stopping_patience=${TRACE_EARLY_STOPPING_PATIENCE}" \
        "early_stopping_min_delta=${TRACE_EARLY_STOPPING_MIN_DELTA}" \
        "eval_start_epoch_by_task=${TRACE_EVAL_START_EPOCH_BY_TASK}" \
        "lora_r=${LORA_R}" \
        "lora_alpha=${LORA_ALPHA}" \
        "lora_dropout=${LORA_DROPOUT}" \
        "lora_layer_start=${LORA_TARGET_LAYER_START}" \
        "lora_layer_end=${LORA_TARGET_LAYER_END}" \
        "train_lora_only=${TRAIN_LORA_ONLY}" \
        "tokenizer_fast=${TOKENIZER_USE_FAST}" \
        "tokenizer_truncation=${TOKENIZER_TRUNCATION_SIDE}" \
        "gradient_checkpointing=${GRADIENT_CHECKPOINTING}" \
        "train_bs=${PER_DEVICE_TRAIN_BATCH_SIZE}" \
        "eval_bs=${PER_DEVICE_EVAL_BATCH_SIZE}" \
        "grad_accum=${GRADIENT_ACCUMULATION_STEPS}" \
        "train_bs_by_task=${PER_DEVICE_TRAIN_BATCH_SIZE_BY_TASK}" \
        "eval_bs_by_task=${PER_DEVICE_EVAL_BATCH_SIZE_BY_TASK}" \
        "grad_accum_by_task=${GRADIENT_ACCUMULATION_STEPS_BY_TASK}" \
        "lr=${LEARNING_RATE}" \
        "weight_decay=${WEIGHT_DECAY}" \
        "scheduler=${LR_SCHEDULER_TYPE}" \
        "warmup=${WARMUP_STEPS}" \
        "seed=${SEED}" \
        "max_source=${MAX_SOURCE_LENGTH}" \
        "srt_max_source=${SRT_MAX_SOURCE_LENGTH}" \
        "max_target=${MAX_TARGET_LENGTH}" \
        "max_new=${MAX_NEW_TOKENS}" \
        "max_train_samples=${MAX_TRAIN_SAMPLES}" \
        "max_eval_samples=${MAX_EVAL_SAMPLES}" \
        "embedding_batch_size=${EMB_BATCH_SIZE}" \
        "router=${ROUTER_TYPE}" \
        "shrinkage=${SRT_SHRINKAGE}" \
        "profile=${SRT_PROFILE}" \
        "max_emb_samples=${SRT_MAX_EMB_SAMPLES}" \
        "components=${SRT_K_COMPONENTS}" \
        "residual_lr=${RESIDUAL_LR}" \
        "residual_epochs=${RESIDUAL_EPOCHS}" \
        "lambda_anchor=${LAMBDA_ANCHOR}" \
        "eta_boundary=${ETA_BOUNDARY}" \
        "n_confident=${N_CONFIDENT}" \
        "n_boundary=${N_BOUNDARY}" \
        "topology_k=${TOPOLOGY_K}" \
        "energy_hidden=${ENERGY_HIDDEN}" \
        "til_degradation=${TIL_DEGRADATION}" \
        "strict_causal=${SIGROUTE_STRICT_CAUSAL}" \
        "dr=${TBDPEN_DR}" \
        "dr_eta=${TBDPEN_DR_ETA}" \
        "dr_tau_g=${TBDPEN_DR_TAU_G}" \
        "dr_kappa_floor=${TBDPEN_DR_KAPPA_FLOOR}" \
        "rarity_gamma=${TBDPEN_RARITY_GAMMA}" \
        "boundary_lambda=${TBDPEN_BOUNDARY_LAMBDA}" \
        "weight_max=${TBDPEN_WEIGHT_MAX}" \
        "weight_strength=${TBDPEN_WEIGHT_STRENGTH}" \
        "normalize_weights=${TBDPEN_NORMALIZE_WEIGHTS}" \
        "alpha_max=${TBDPEN_ALPHA_MAX}" \
        "label_smoothing=${TBDPEN_LABEL_SMOOTHING}" \
        "kl_beta=${TBDPEN_KL_BETA}" \
        "lora_plus_lr_a=${TBDPEN_LORA_PLUS_LR_A}" \
        "lora_plus_lr_b=${TBDPEN_LORA_PLUS_LR_B}" \
        "no_noise=${TBDPEN_NO_NOISE}" \
        "no_kl=${TBDPEN_NO_KL}" \
        "reuse_precomputed_trace=${TRACE_REUSE_PRECOMPUTED_EMBEDDINGS}" \
        "require_arrival_cache=${SIGROUTE_REQUIRE_ARRIVAL_CACHE}" \
        "reject_prompt_cache=${SIGROUTE_REJECT_PROMPT_CACHE}" \
        "reject_label_cache=${SIGROUTE_REJECT_LABEL_CACHE}" \
        "tokenizer_fast=${SEPIA_TOKENIZER_USE_FAST:-0}" \
        "prepend_bos=${SEPIA_PREPEND_BOS:-0}" \
        "use_gqa=${SEPIA_USE_GQA:-0}" \
        "extra_args=${extra_args_joined}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

payload = {}
for item in sys.argv[1:]:
    key, value = item.split("=", 1)
    payload[key] = value

# A path alone is insufficient for a resume contract: a DeepSpeed or sourced
# config file can change in place between two launches.  Hashing these small
# config files makes that change fail closed without hashing data or model
# weights on every task.
for key in ("config_path", "ds_config"):
    path = Path(payload.get(key, ""))
    payload[f"{key}_sha256"] = (
        hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    )
encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
print(hashlib.sha256(encoded.encode("utf-8")).hexdigest())
PY
}

validate_trace_data() {
    local missing=0
    if [[ ! -d "${TRACE_DATA_DIR}" ]]; then
        echo "[ERROR] TRACE data directory not found: ${TRACE_DATA_DIR}" >&2
        missing=1
    else
        for task in "${TASK_ORDER[@]}"; do
            local task_dir="${TRACE_DATA_DIR}/${task}"
            if [[ ! -d "${task_dir}" ]]; then
                echo "[ERROR] Missing TRACE task directory: ${task_dir}" >&2
                missing=1
                continue
            fi
            if [[ ! -f "${task_dir}/train.json" ]]; then
                echo "[ERROR] Missing ${task}/train.json" >&2
                missing=1
            fi
            if [[ ! -f "${task_dir}/test.json" ]]; then
                echo "[ERROR] Missing ${task}/test.json" >&2
                missing=1
            fi
            if [[ ! -f "${task_dir}/eval.json" && ! -f "${task_dir}/dev.json" && ! -f "${task_dir}/validation.json" ]]; then
                echo "[ERROR] Missing ${task}/eval.json, dev.json, or validation.json" >&2
                missing=1
            fi
        done
    fi

    if [[ "${missing}" -ne 0 ]]; then
        echo "[ERROR] Pass the processed TRACE folder with --data_dir PATH after downloading/preparing it manually." >&2
        exit 1
    fi
}

checkpoint_complete() {
    "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/evaluation/checkpointing.py" checkpoint-complete \
        --path "$1" \
        --router_type "${ROUTER_TYPE}"
}

causal_checkpoint_complete() {
    local checkpoint_path="$1"
    local arrival_prefix="$2"
    "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/evaluation/checkpointing.py" causal-checkpoint-complete \
        --path "${checkpoint_path}" \
        --router_type "${ROUTER_TYPE}" \
        --arrival_prefix "${arrival_prefix}" \
        --dr_enabled "${TBDPEN_DR}" \
        --dr_eta "${TBDPEN_DR_ETA}" \
        --dr_tau_g "${TBDPEN_DR_TAU_G}" \
        --dr_kappa_floor "${TBDPEN_DR_KAPPA_FLOOR}" \
        --causal_run_contract "${CAUSAL_RUN_CONTRACT}"
}

round_complete() {
    "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/evaluation/checkpointing.py" round-complete \
        --prediction_dir "${PREDICTIONS_DIR}" \
        --task_order "${TASK_ORDER_STR}" \
        --round "$1"
}

prediction_complete() {
    "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/evaluation/checkpointing.py" prediction-complete \
        --path "$1"
}

task_override() {
    local csv="$1"
    local task="$2"
    local default="$3"
    local item key value
    IFS=',' read -r -a _task_override_items <<< "${csv}"
    for item in "${_task_override_items[@]+"${_task_override_items[@]}"}"; do
        item="${item//[[:space:]]/}"
        [[ -z "${item}" || "${item}" != *=* ]] && continue
        key="${item%%=*}"
        value="${item#*=}"
        if [[ "${key}" == "${task}" ]]; then
            printf '%s' "${value}"
            return 0
        fi
    done
    printf '%s' "${default}"
}

mkdir -p "${OUTPUTS_DIR}" "${PREDICTIONS_DIR}"
resolve_ds_config
validate_trace_data

# Resolve the DeepSpeed path before hashing the stream contract.  Otherwise a
# first run could hash an unresolved default while a resumed/eval process hashes
# the resolved path and incorrectly rejects an otherwise identical stream.
CAUSAL_RUN_CONTRACT=""
if [[ "${TBDPEN_EXPERT_OPT}" -eq 1 ]]; then
    CAUSAL_RUN_CONTRACT="$(compute_causal_run_contract)"
fi

log "=================================================="
log "SEPIA/TIL TRACE Continual Learning"
log "CONFIG:     ${CONFIG_PATH:-<none>}"
log "MODEL:      ${MODEL_NAME_OR_PATH}"
log "ORDER:      ${ORDER_KEY}"
log "TASKS:      ${TASK_ORDER_STR}"
log "EPOCHS:     ${DEFAULT_EPOCHS_CSV}${NUM_TRAIN_EPOCHS:+ (overridden by --num_train_epochs=${NUM_TRAIN_EPOCHS})}"
log "DATA:       ${TRACE_DATA_DIR}"
log "RUN_NAME:   ${RUN_NAME}"
[[ -n "${TURN}" ]] && log "TURN:       run #${TURN} (directory suffix only; seed=${SEED})"
log "LOG_DIR:    ${LOG_DIR}"
log "DS_CONFIG:  ${DS_CONFIG}"
log "ROUTER:     ${ROUTER_TYPE}"
log "HYPER:      lora_r=${LORA_R}, lora_alpha=${LORA_ALPHA}, train_bs=${PER_DEVICE_TRAIN_BATCH_SIZE}, eval_bs=${PER_DEVICE_EVAL_BATCH_SIZE}, grad_accum=${GRADIENT_ACCUMULATION_STEPS}"
log "ANYSSR:     lora_layers=${LORA_TARGET_LAYER_START}:${LORA_TARGET_LAYER_END}, lora_only=${TRAIN_LORA_ONLY}, tokenizer_fast=${TOKENIZER_USE_FAST}, truncation=${TOKENIZER_TRUNCATION_SIDE}, grad_ckpt=${GRADIENT_CHECKPOINTING}"
log "TASK_BATCH: train_by_task=${PER_DEVICE_TRAIN_BATCH_SIZE_BY_TASK:-<none>}, eval_by_task=${PER_DEVICE_EVAL_BATCH_SIZE_BY_TASK:-<none>}, accum_by_task=${GRADIENT_ACCUMULATION_STEPS_BY_TASK:-<none>}"
log "OPT:        lr=${LEARNING_RATE}, weight_decay=${WEIGHT_DECAY}, scheduler=${LR_SCHEDULER_TYPE}, warmup=${WARMUP_STEPS}, seed=${SEED}"
log "LENGTHS:    expert_source=${MAX_SOURCE_LENGTH}, router_source=${SRT_MAX_SOURCE_LENGTH}, target=${MAX_TARGET_LENGTH}, new_tokens=${MAX_NEW_TOKENS}"
log "RESUME:     smart_resume=${SMART_RESUME}"
log "PREDICT:    skip_after_train=${SKIP_CONTINUAL_PREDICT_AFTER_TRAIN}, current_task_only=${EVAL_CURRENT_TASK_ONLY_AFTER_TRAIN}"
log "EVAL_SPLIT: ${EVAL_SPLIT}"
log "GEOMETRY:   signature_only=${SIGROUTE_STRICT_CAUSAL}, tbdpen_expert_opt=${TBDPEN_EXPERT_OPT}, K=${SRT_K_COMPONENTS}, topology_k=${TOPOLOGY_K}, energy_hidden=${ENERGY_HIDDEN}, til_degradation=${TIL_DEGRADATION}"
log "DR:         enabled=${TBDPEN_DR}, eta=${TBDPEN_DR_ETA}, tau_g=${TBDPEN_DR_TAU_G}, kappa_floor=${TBDPEN_DR_KAPPA_FLOOR}"
log "EMB_DIR:    ${EMBEDDING_DIR}"
log "CACHE:      reuse_precomputed_trace=${TRACE_REUSE_PRECOMPUTED_EMBEDDINGS}, require_arrival_cache=${SIGROUTE_REQUIRE_ARRIVAL_CACHE}, reject_prompt_cache=${SIGROUTE_REJECT_PROMPT_CACHE}, reject_label_cache=${SIGROUTE_REJECT_LABEL_CACHE}"
[[ -n "${CAUSAL_RUN_CONTRACT}" ]] && log "CONTRACT:   ${CAUSAL_RUN_CONTRACT}"
log "EXTRA:      ${EXTRA_ARGS[*]:-<none>}"
log "=================================================="

# ── Phase dispatch: extract | train | eval | all ────────────────────────────
run_eval_phase() {   # delegate to the standalone PURE-eval pipeline (logic unchanged)
    local EVAL_ARGS=( --order "${ORDER_KEY}" --data_dir "${TRACE_DATA_DIR}"
        --model "${MODEL_NAME_OR_PATH}" --num_gpus "${NUM_GPUS}"
        --log_dir "${LOG_DIR}" --run_name "${RUN_NAME}" --seed "${SEED}" )
    # CRITICAL: forward the SAME config used for training. Without it the eval
    # shell falls back to its TRACE default (trace_seekr) → wrong lora_r / target
    # length / srt_profile for SuperNI|Long, and lora_r mismatch CRASHES the load.
    [[ -n "${CONFIG_PATH:-}" ]] && EVAL_ARGS+=( --config "${CONFIG_PATH}" )
    [[ -n "${DS_CONFIG:-}" ]] && EVAL_ARGS+=( --ds_config "${DS_CONFIG}" )
    EVAL_ARGS+=(
        --eval_split "${EVAL_SPLIT}"
        --srt_K_components "${SRT_K_COMPONENTS}"
        --topology_k "${TOPOLOGY_K}"
        --energy_hidden "${ENERGY_HIDDEN}"
    )
    [[ "${ORACLE_CURRENT_TASK_ONLY}" -eq 1 ]] && EVAL_ARGS+=( --oracle_current_task_only )
    if [[ "${TBDPEN_EXPERT_OPT}" -eq 1 ]]; then
        EVAL_ARGS+=(
            --require_strict_causal
            --expected_dr_enabled "${TBDPEN_DR}"
            --expected_dr_eta "${TBDPEN_DR_ETA}"
            --expected_dr_tau_g "${TBDPEN_DR_TAU_G}"
            --expected_dr_kappa_floor "${TBDPEN_DR_KAPPA_FLOOR}"
            --expected_causal_run_contract "${CAUSAL_RUN_CONTRACT}"
        )
    fi
    [[ "${DRY_RUN}" -eq 1 ]] && EVAL_ARGS+=( --dry_run )
    exec bash "${SCRIPT_DIR}/run_sepia_trace_llama_eval.sh" "${EVAL_ARGS[@]}"
}
if [[ "${PHASE}" == "eval" ]]; then
    log "[eval] phase → run_sepia_trace_llama_eval.sh (pure eval, no training)"
    run_eval_phase
fi

assert_arrival_only_embedding_cache() {
    # Strongest audit mode: future-task cache directories must not even exist.
    # The default TRACE mode permits a precomputed frozen feature store because
    # the worker is separately constrained to open only its current task file.
    local allowed_count="$1"
    local task_dir cache_task idx allowed=0
    [[ -d "${EMBEDDING_DIR}" ]] || return 0
    while IFS= read -r task_dir; do
        cache_task="${task_dir##*/}"
        allowed=0
        for ((idx = 0; idx < allowed_count; idx++)); do
            if [[ "${cache_task}" == "${TASK_ORDER[$idx]}" ]]; then
                allowed=1
                break
            fi
        done
        if [[ "${allowed}" -ne 1 ]]; then
            echo "[ERROR] Future-task embedding cache found in arrival-only mode: ${task_dir}" >&2
            echo "[ERROR] At this point only the first ${allowed_count} arrived task(s) may exist under ${EMBEDDING_DIR}." >&2
            echo "[ERROR] Use a fresh --run_name/EMBEDDING_DIR or set SIGROUTE_REQUIRE_ARRIVAL_CACHE=0 for the frozen TRACE cache policy." >&2
            exit 2
        fi
    done < <(find "${EMBEDDING_DIR}" -mindepth 1 -maxdepth 1 -type d -print)
}

validate_embedding_cache_archive() {
    # Read ZIP metadata only.  Do not deserialize the embedding matrix during
    # this preflight; the trainer will load only the current task's `embeddings`
    # array after its causal router/LoRA checks pass.
    local emb_path="$1"
    local task_name="$2"
    "${PYTHON_BIN}" - "${emb_path}" "${task_name}" "${SIGROUTE_REJECT_PROMPT_CACHE}" "${SIGROUTE_REJECT_LABEL_CACHE}" <<'PY'
import sys
import zipfile
from pathlib import Path

path = Path(sys.argv[1])
task = sys.argv[2]
reject_prompts = sys.argv[3] == "1"
reject_labels = sys.argv[4] == "1"
try:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
except (OSError, zipfile.BadZipFile) as exc:
    raise SystemExit(f"[CACHE-CHECK] invalid NPZ archive for {task}: {path}: {exc}")
if "embeddings.npy" not in names:
    raise SystemExit(f"[CACHE-CHECK] {path} has no embeddings.npy entry")
if reject_prompts and "prompts.npy" in names:
    raise SystemExit(
        f"[CACHE-CHECK] {path} stores prompts.npy; refuse prompt-bearing cache "
        "for a no-old-text SigRoute run. Re-extract without --save_text."
    )
if reject_labels and "labels.npy" in names:
    raise SystemExit(
        f"[CACHE-CHECK] {path} stores labels.npy; refuse target-text cache "
        "for a no-old-text SigRoute run. Run "
        "src/sigroute/embeddings/sanitize_cache.py first."
    )
print(f"[CACHE-CHECK] valid current-task archive: task={task}, file={path}")
PY
}

validate_trace_embedding_cache_metadata() {
    # The cache must have been produced by the same frozen route encoder setup.
    # Path basenames permit a local checkpoint path and its Kaggle-mounted copy
    # to be treated as the same model, while chat/HF checkpoint mixups fail.
    local meta_path="${EMBEDDING_DIR}/embedding_run_config.json"
    [[ -f "${meta_path}" ]] || {
        log "[CACHE-CHECK] No embedding_run_config.json; archive identity was checked, encoder metadata unavailable."
        return 0
    }
    "${PYTHON_BIN}" - "${meta_path}" "${MODEL_NAME_OR_PATH}" "${SRT_PROFILE}" "${SRT_MAX_SOURCE_LENGTH}" <<'PY'
import json
import sys
from pathlib import Path

meta_path = Path(sys.argv[1])
expected_model, expected_profile, expected_length = sys.argv[2:]
try:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
except Exception as exc:
    raise SystemExit(f"[CACHE-CHECK] cannot read {meta_path}: {exc}")

stored_model = str(meta.get("model_name_or_path", ""))
if stored_model and Path(stored_model).name != Path(expected_model).name:
    raise SystemExit(
        "[CACHE-CHECK] frozen encoder mismatch: "
        f"cache={stored_model!r}, run={expected_model!r}"
    )
stored_profile = meta.get("srt_profile")
if stored_profile is not None and str(stored_profile) != expected_profile:
    raise SystemExit(
        "[CACHE-CHECK] srt_profile mismatch: "
        f"cache={stored_profile!r}, run={expected_profile!r}"
    )
stored_length = meta.get("max_source_length")
if stored_length is not None and int(stored_length) != int(expected_length):
    raise SystemExit(
        "[CACHE-CHECK] max_source_length mismatch: "
        f"cache={stored_length!r}, run={expected_length!r}"
    )
print(
    "[CACHE-CHECK] frozen encoder metadata matches: "
    f"model={stored_model or '<unspecified>'}, profile={stored_profile}, max_source_length={stored_length}"
)
PY
}

ensure_arrival_embeddings() {
    local task_id="$1"
    local task_name="$2"
    local emb_path="${EMBEDDING_DIR}/${task_name}/train.npz"
    local invalid_path=""
    local allowed_count=$((task_id + 1))

    [[ "${TBDPEN_EXPERT_OPT}" -eq 1 ]] || return 0
    CURRENT_EMBEDDING_CACHE_ORIGIN="arrival_extract"
    if ! precomputed_trace_cache_allowed; then
        assert_arrival_only_embedding_cache "${allowed_count}"
    fi
    if [[ -f "${emb_path}" ]]; then
        if validate_embedding_cache_archive "${emb_path}" "${task_name}"; then
            if is_trace_order; then
                validate_trace_embedding_cache_metadata
            fi
            if precomputed_trace_cache_allowed; then
                CURRENT_EMBEDDING_CACHE_ORIGIN="precomputed_trace"
                log "[CAUSAL-CACHE] Reusing frozen TRACE cache for current task only: ${emb_path}"
            else
                log "[CAUSAL-CACHE] Reusing arrival-only current-task cache: ${emb_path}"
            fi
        else
            invalid_path="${emb_path}.invalid.$(date '+%Y%m%d%H%M%S')"
            mv "${emb_path}" "${invalid_path}"
            log "[CAUSAL-CACHE] Invalid cache preserved at ${invalid_path}; re-extracting only ${task_name}"
        fi
    fi
    if [[ ! -f "${emb_path}" ]]; then
        log "[CAUSAL-CACHE] Extracting only arrived task ${task_id}: ${task_name}"
        local EMB_CMD=(
            "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/embeddings/extract_trace.py"
            --model "${MODEL_NAME_OR_PATH}"
            --data_dir "${TRACE_DATA_DIR}"
            --output_dir "${EMBEDDING_DIR}"
            --order "${ORDER_KEY}"
            --task_order "${task_name}"
            --splits train
            --srt_profile "${SRT_PROFILE}"
            --max_source_length "${SRT_MAX_SOURCE_LENGTH}"
            --batch_size "${EMB_BATCH_SIZE}"
            --bf16
        )
        [[ -n "${MAX_TRAIN_SAMPLES}" ]] && EMB_CMD+=(--max_train_samples "${MAX_TRAIN_SAMPLES}")
        [[ -n "${USE_AUTH_TOKEN_FLAG}" ]] && EMB_CMD+=("${USE_AUTH_TOKEN_FLAG}")
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            printf '%q ' "${EMB_CMD[@]}"; printf '\n'
        else
            "${EMB_CMD[@]}"
        fi
    fi
    if [[ "${DRY_RUN}" -ne 1 ]]; then
        [[ -f "${emb_path}" ]] || {
            echo "[ERROR] Arrival-only embedding extraction did not create ${emb_path}" >&2
            exit 1
        }
        validate_embedding_cache_archive "${emb_path}" "${task_name}"
        if ! precomputed_trace_cache_allowed; then
            assert_arrival_only_embedding_cache "${allowed_count}"
        fi
        printf '%s\t%s\t%s\n' "${task_id}" "${task_name}" "${CURRENT_EMBEDDING_CACHE_ORIGIN}" \
            >> "${OUTPUTS_DIR}/embedding_cache_access.tsv"
    fi
}

if [[ "${TBDPEN_EXPERT_OPT}" -eq 1 && "${PHASE}" == "extract" ]]; then
    echo "[ERROR] PHASE=extract would precompute the full task stream and is disabled for strict expert geometry." >&2
    echo "[ERROR] The canonical train loop may reuse an existing frozen TRACE cache, but it never performs a full-stream extraction itself." >&2
    exit 2
fi

if [[ "${EXTRACT_EMBEDDINGS}" -eq 1 && "${TBDPEN_EXPERT_OPT}" -ne 1 ]]; then
    FIRST_TASK="${TASK_ORDER[0]}"
    if [[ -f "${EMBEDDING_DIR}/${FIRST_TASK}/train.npz" ]]; then
        log "[PHASE-1] Embeddings already present at ${EMBEDDING_DIR}; skipping extraction"
    else
        log "[PHASE-1] Extracting frozen embeddings for ${NUM_TASKS} tasks -> ${EMBEDDING_DIR}"
        EMB_CMD=(
            "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/embeddings/extract_trace.py"
            --model "${MODEL_NAME_OR_PATH}"
            --data_dir "${TRACE_DATA_DIR}"
            --output_dir "${EMBEDDING_DIR}"
            --task_order "${TASK_ORDER_STR}"
            --splits train
            --srt_profile "${SRT_PROFILE}"
            --max_source_length "${SRT_MAX_SOURCE_LENGTH}"
            --batch_size "${EMB_BATCH_SIZE}"
            --bf16
        )
        [[ -n "${USE_AUTH_TOKEN_FLAG}" ]] && EMB_CMD+=("${USE_AUTH_TOKEN_FLAG}")
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            printf '%q ' "${EMB_CMD[@]}"; printf '\n'
        else
            "${EMB_CMD[@]}"
        fi
    fi
elif [[ "${EXTRACT_EMBEDDINGS}" -eq 1 ]]; then
    log "[CAUSAL-CACHE] Ignoring full-stream EXTRACT_EMBEDDINGS=1; extraction is deferred to each arrival."
fi

if [[ "${PHASE}" == "extract" ]]; then
    log "[extract] phase complete (embeddings only)."
    exit 0
fi

if [[ "${SMART_RESUME}" -eq 1 && "${DRY_RUN}" -ne 1 ]]; then
    log "[RESUME] Initial smart-scan"
    "${PYTHON_BIN}" "${REPO_ROOT}/src/sigroute/evaluation/checkpointing.py" scan \
        --outputs_dir "${OUTPUTS_DIR}" \
        --prediction_dir "${PREDICTIONS_DIR}" \
        --task_order "${TASK_ORDER_STR}" \
        --router_type "${ROUTER_TYPE}" || true
fi

if [[ "${PHASE}" == "train" || "${PHASE}" == "all" ]]; then
    SKIP_CONTINUAL_PREDICT_AFTER_TRAIN=1   # phased: training never evals
fi

PREVIOUS_LORA_PATHS=""
PREV_SRT_PATH=""

for ((TASK_ID = 0; TASK_ID < NUM_TASKS; TASK_ID++)); do
    TASK_NAME="${TASK_ORDER[$TASK_ID]}"
    TASK_NUM=$((TASK_ID + 1))
    OUTPUT_DIR="${OUTPUTS_DIR}/${TASK_NUM}-${TASK_NAME}"

    if [[ -n "${NUM_TRAIN_EPOCHS}" ]]; then
        TASK_EPOCHS="${NUM_TRAIN_EPOCHS}"
    else
        TASK_EPOCHS="${DEFAULT_EPOCHS[$TASK_ID]}"
    fi
    TASK_TRAIN_BATCH=$(task_override "${PER_DEVICE_TRAIN_BATCH_SIZE_BY_TASK}" "${TASK_NAME}" "${PER_DEVICE_TRAIN_BATCH_SIZE}")
    TASK_EVAL_BATCH=$(task_override "${PER_DEVICE_EVAL_BATCH_SIZE_BY_TASK}" "${TASK_NAME}" "${PER_DEVICE_EVAL_BATCH_SIZE}")
    TASK_GRAD_ACCUM=$(task_override "${GRADIENT_ACCUMULATION_STEPS_BY_TASK}" "${TASK_NAME}" "${GRADIENT_ACCUMULATION_STEPS}")
    TASK_EVAL_START_EPOCH=$(task_override "${TRACE_EVAL_START_EPOCH_BY_TASK}" "${TASK_NAME}" "0")

    # Geometry tasks = SEEN tasks only (1..t). Using all 15 would be future
    # leakage and would make the router non-incremental (wrong continual OP/BWT).
    SEEN_TASKS_ARR=("${TASK_ORDER[@]:0:$((TASK_ID + 1))}")
    SEEN_TASKS_STR=$(IFS=','; echo "${SEEN_TASKS_ARR[*]}")

    log ""
    log "--------------------------------------------------"
    log "TASK ${TASK_NUM}/${NUM_TASKS}: ${TASK_NAME}"
    log "EPOCHS:    ${TASK_EPOCHS} (dev eval starts at ${TASK_EVAL_START_EPOCH})"
    log "BATCH:     train_bs=${TASK_TRAIN_BATCH}, eval_bs=${TASK_EVAL_BATCH}, grad_accum=${TASK_GRAD_ACCUM}"
    log "OUTPUT:    ${OUTPUT_DIR}"
    log "PREV LORA: ${PREVIOUS_LORA_PATHS:-<none>}"
    log "SRT PATH:  ${PREV_SRT_PATH:-<none>}"
    log "--------------------------------------------------"

    mkdir -p "${OUTPUT_DIR}"

    PREV_LORA_ARGS=()
    if [[ -n "${PREVIOUS_LORA_PATHS}" ]]; then
        PREV_LORA_ARGS=(--previous_lora_path "${PREVIOUS_LORA_PATHS}")
    fi

    SRT_LOAD_ARGS=()
    if [[ -n "${PREV_SRT_PATH}" ]]; then
        SRT_LOAD_ARGS=(--srt_load_path "${PREV_SRT_PATH}")
    fi

    AUTH_ARGS=()
    if [[ -n "${USE_AUTH_TOKEN_FLAG}" ]]; then
        AUTH_ARGS=("${USE_AUTH_TOKEN_FLAG}")
    fi

    MAX_TRAIN_ARGS=()
    if [[ -n "${MAX_TRAIN_SAMPLES}" ]]; then
        MAX_TRAIN_ARGS=(--max_train_samples "${MAX_TRAIN_SAMPLES}")
    fi

    MAX_EVAL_ARGS=()
    if [[ -n "${MAX_EVAL_SAMPLES}" ]]; then
        MAX_EVAL_ARGS=(--max_eval_samples "${MAX_EVAL_SAMPLES}")
    fi

    CMD=(
        deepspeed
        --num_gpus="${NUM_GPUS}"
        --master_port "$((29600 + TASK_ID))"
        "${REPO_ROOT}/entrypoints/run_sepia_trace_llama_cl.py"
        --order "${ORDER_KEY}"
        # The training worker receives only the arrived prefix. The shell keeps
        # the full benchmark order solely to schedule later processes and to run
        # the separate post-training evaluator.
        --task_order "${SEEN_TASKS_STR}"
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
        --per_device_train_batch_size "${TASK_TRAIN_BATCH}"
        --per_device_eval_batch_size "${TASK_EVAL_BATCH}"
        --gradient_accumulation_steps "${TASK_GRAD_ACCUM}"
        --learning_rate "${LEARNING_RATE}"
        --weight_decay "${WEIGHT_DECAY}"
        --lr_scheduler_type "${LR_SCHEDULER_TYPE}"
        --num_train_epochs "${TASK_EPOCHS}"
        --eval_every_epochs "${EVAL_EVERY_EPOCHS}"
        --trace_early_stopping_patience "${TRACE_EARLY_STOPPING_PATIENCE}"
        --trace_early_stopping_min_delta "${TRACE_EARLY_STOPPING_MIN_DELTA}"
        --trace_eval_start_epoch "${TASK_EVAL_START_EPOCH}"
        --warmup_steps "${WARMUP_STEPS}"
        --max_source_length "${MAX_SOURCE_LENGTH}"
        --max_target_length "${MAX_TARGET_LENGTH}"
        --max_new_tokens "${MAX_NEW_TOKENS}"
        --router_type "${ROUTER_TYPE}"
        --srt_shrinkage "${SRT_SHRINKAGE}"
        --srt_profile "${SRT_PROFILE}"
        --srt_max_emb_samples "${SRT_MAX_EMB_SAMPLES}"
        --srt_K_components "${SRT_K_COMPONENTS}"
        --residual_lr "${RESIDUAL_LR}"
        --residual_epochs "${RESIDUAL_EPOCHS}"
        --lambda_anchor "${LAMBDA_ANCHOR}"
        --eta_boundary "${ETA_BOUNDARY}"
        --n_confident "${N_CONFIDENT}"
        --n_boundary "${N_BOUNDARY}"
        --use_srt_router
        --bf16
        --deepspeed "${DS_CONFIG}"
        --logging_steps 10
        --seed "${SEED}"
        --topology_k "${TOPOLOGY_K}"
        --energy_hidden "${ENERGY_HIDDEN}"
    )
    [[ "${TRAIN_LORA_ONLY}" -eq 1 ]] && CMD+=(--train_lora_only)
    [[ "${TOKENIZER_USE_FAST}" -eq 1 ]] && CMD+=(--tokenizer_use_fast)
    if [[ "${GRADIENT_CHECKPOINTING}" -eq 1 ]]; then
        CMD+=(--gradient_checkpointing)
    else
        CMD+=(--no_gradient_checkpointing)
    fi
    if [[ "${TIL_DEGRADATION}" -eq 1 ]]; then
        CMD+=(--til_degradation)
    else
        CMD+=(--no_til_degradation)
    fi
    if [[ "${SKIP_CONTINUAL_PREDICT_AFTER_TRAIN}" -eq 1 ]]; then
        CMD+=(--skip_continual_predict_after_train)
    fi
    # ── Signature-only geometry-guided expert training ─────────────────────
    if [[ "${TBDPEN_EXPERT_OPT}" -eq 1 ]]; then
        CMD+=(
            --tbdpen_expert_opt
            --tbdpen_expert_embedding_dir "${EMBEDDING_DIR}"
            --tbdpen_expert_geometry_tasks "${SEEN_TASKS_STR}"
            --tbdpen_rarity_gamma "${TBDPEN_RARITY_GAMMA}"
            --tbdpen_boundary_lambda "${TBDPEN_BOUNDARY_LAMBDA}"
            --tbdpen_weight_max "${TBDPEN_WEIGHT_MAX}"
            --tbdpen_weight_strength "${TBDPEN_WEIGHT_STRENGTH}"
            --tbdpen_alpha_max "${TBDPEN_ALPHA_MAX}"
            --tbdpen_label_smoothing "${TBDPEN_LABEL_SMOOTHING}"
            --tbdpen_kl_beta "${TBDPEN_KL_BETA}"
            --tbdpen_lora_plus_lr_a "${TBDPEN_LORA_PLUS_LR_A}"
            --tbdpen_lora_plus_lr_b "${TBDPEN_LORA_PLUS_LR_B}"
            --causal_run_contract "${CAUSAL_RUN_CONTRACT}"
        )
        [[ "${TBDPEN_NORMALIZE_WEIGHTS}" -eq 1 ]] && CMD+=(--tbdpen_normalize_weights)
        [[ "${TBDPEN_NO_NOISE}" -eq 1 ]] && CMD+=(--tbdpen_no_noise)
        [[ "${TBDPEN_NO_KL}" -eq 1 ]] && CMD+=(--tbdpen_no_kl)
        # Directed Reclaimability: paper g_ut gate + current-task teacher KL.
        [[ "${TBDPEN_DR}" -eq 1 ]] && CMD+=(
            --tbdpen_dr
            --tbdpen_dr_eta "${TBDPEN_DR_ETA}"
            --tbdpen_dr_tau_g "${TBDPEN_DR_TAU_G}"
            --tbdpen_dr_kappa_floor "${TBDPEN_DR_KAPPA_FLOOR}"
        )
    fi
    if [[ ${#AUTH_ARGS[@]} -gt 0 ]]; then
        CMD+=("${AUTH_ARGS[@]}")
    fi
    if [[ ${#PREV_LORA_ARGS[@]} -gt 0 ]]; then
        CMD+=("${PREV_LORA_ARGS[@]}")
    fi
    if [[ ${#SRT_LOAD_ARGS[@]} -gt 0 ]]; then
        CMD+=("${SRT_LOAD_ARGS[@]}")
    fi
    if [[ ${#MAX_TRAIN_ARGS[@]} -gt 0 ]]; then
        CMD+=("${MAX_TRAIN_ARGS[@]}")
    fi
    if [[ ${#MAX_EVAL_ARGS[@]} -gt 0 ]]; then
        CMD+=("${MAX_EVAL_ARGS[@]}")
    fi
    if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        CMD+=("${EXTRA_ARGS[@]}")
    fi

    CUR_SAVED="${OUTPUT_DIR}/saved_weights"
    if [[ "${SMART_RESUME}" -eq 1 && "${DRY_RUN}" -ne 1 ]] && checkpoint_complete "${CUR_SAVED}"; then
        if [[ "${TBDPEN_EXPERT_OPT}" -eq 1 ]] && ! causal_checkpoint_complete "${CUR_SAVED}" "${SEEN_TASKS_STR}"; then
            echo "[ERROR] Refusing to resume non-strict checkpoint: ${CUR_SAVED}" >&2
            echo "[ERROR] Use a fresh --run_name/EMBEDDING_DIR and rerun this task under the causal protocol." >&2
            exit 2
        fi
        log "[RESUME] Found complete checkpoint for task ${TASK_NUM}: ${CUR_SAVED}"
        if [[ "${SKIP_CONTINUAL_PREDICT_AFTER_TRAIN}" -eq 1 ]]; then
            log "[RESUME] Save-only mode; skipping prediction check for ${TASK_NAME}"
        elif [[ "${EVAL_CURRENT_TASK_ONLY_AFTER_TRAIN}" -eq 1 ]]; then
            CUR_PREDICTION="${PREDICTIONS_DIR}/results-${TASK_ID}-${TASK_ID}-${TASK_NAME}.json"
            if prediction_complete "${CUR_PREDICTION}"; then
                log "[RESUME] Current-task test prediction is complete; skipping eval for ${TASK_NAME}"
            else
                log "[RESUME] Current-task test prediction is incomplete; running predict-only for ${TASK_NAME}"
                EVAL_CMD=(
                    deepspeed
                    --num_gpus="${NUM_GPUS}"
                    --master_port "$((29700 + TASK_ID))"
                    "${REPO_ROOT}/entrypoints/run_sepia_trace_llama_cl.py"
                    --predict_only
                    --checkpoint_dir "${CUR_SAVED}"
                    --skip_existing_predictions
                    --eval_current_task_only_after_train
                    --order "${ORDER_KEY}"
                    --task_order "${SEEN_TASKS_STR}"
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
                    --per_device_train_batch_size "${TASK_TRAIN_BATCH}"
                    --per_device_eval_batch_size "${TASK_EVAL_BATCH}"
                    --gradient_accumulation_steps "${TASK_GRAD_ACCUM}"
                    --learning_rate "${LEARNING_RATE}"
                    --weight_decay "${WEIGHT_DECAY}"
                    --lr_scheduler_type "${LR_SCHEDULER_TYPE}"
                    --num_train_epochs "${TASK_EPOCHS}"
                    --eval_every_epochs "${EVAL_EVERY_EPOCHS}"
                    --warmup_steps "${WARMUP_STEPS}"
                    --max_source_length "${MAX_SOURCE_LENGTH}"
                    --max_target_length "${MAX_TARGET_LENGTH}"
                    --max_new_tokens "${MAX_NEW_TOKENS}"
                    --router_type "${ROUTER_TYPE}"
                    --srt_shrinkage "${SRT_SHRINKAGE}"
                    --srt_profile "${SRT_PROFILE}"
                    --srt_max_emb_samples "${SRT_MAX_EMB_SAMPLES}"
                    --srt_K_components "${SRT_K_COMPONENTS}"
                    --residual_lr "${RESIDUAL_LR}"
                    --residual_epochs "${RESIDUAL_EPOCHS}"
                    --lambda_anchor "${LAMBDA_ANCHOR}"
                    --eta_boundary "${ETA_BOUNDARY}"
                    --n_confident "${N_CONFIDENT}"
                    --n_boundary "${N_BOUNDARY}"
                    --use_srt_router
                    --bf16
                    --deepspeed "${DS_CONFIG}"
                    --logging_steps 10
                    --seed "${SEED}"
                    --topology_k "${TOPOLOGY_K}"
                    --energy_hidden "${ENERGY_HIDDEN}"
                    --srt_load_path "${CUR_SAVED}"
                )
                [[ "${TRAIN_LORA_ONLY}" -eq 1 ]] && EVAL_CMD+=(--train_lora_only)
                [[ "${TOKENIZER_USE_FAST}" -eq 1 ]] && EVAL_CMD+=(--tokenizer_use_fast)
                if [[ "${TIL_DEGRADATION}" -eq 1 ]]; then
                    EVAL_CMD+=(--til_degradation)
                else
                    EVAL_CMD+=(--no_til_degradation)
                fi
                if [[ ${#AUTH_ARGS[@]} -gt 0 ]]; then
                    EVAL_CMD+=("${AUTH_ARGS[@]}")
                fi
                if [[ ${#PREV_LORA_ARGS[@]} -gt 0 ]]; then
                    EVAL_CMD+=("${PREV_LORA_ARGS[@]}")
                fi
                if [[ ${#MAX_EVAL_ARGS[@]} -gt 0 ]]; then
                    EVAL_CMD+=("${MAX_EVAL_ARGS[@]}")
                fi
                if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
                    EVAL_CMD+=("${EXTRA_ARGS[@]}")
                fi
                "${EVAL_CMD[@]}" 2>&1 | tee "${OUTPUT_DIR}/predict_only.log"
            fi
        elif round_complete "${TASK_ID}"; then
            log "[RESUME] Prediction round ${TASK_ID} is complete; skipping train/eval for ${TASK_NAME}"
        else
            log "[RESUME] Prediction round ${TASK_ID} is incomplete; running predict-only for ${TASK_NAME}"
            EVAL_CMD=(
                deepspeed
                --num_gpus="${NUM_GPUS}"
                --master_port "$((29700 + TASK_ID))"
                "${REPO_ROOT}/entrypoints/run_sepia_trace_llama_cl.py"
                --predict_only
                --checkpoint_dir "${CUR_SAVED}"
                --skip_existing_predictions
                --order "${ORDER_KEY}"
                --task_order "${SEEN_TASKS_STR}"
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
                --per_device_train_batch_size "${TASK_TRAIN_BATCH}"
                --per_device_eval_batch_size "${TASK_EVAL_BATCH}"
                --gradient_accumulation_steps "${TASK_GRAD_ACCUM}"
                --learning_rate "${LEARNING_RATE}"
                --weight_decay "${WEIGHT_DECAY}"
                --lr_scheduler_type "${LR_SCHEDULER_TYPE}"
                --num_train_epochs "${TASK_EPOCHS}"
                --eval_every_epochs "${EVAL_EVERY_EPOCHS}"
                --warmup_steps "${WARMUP_STEPS}"
                --max_source_length "${MAX_SOURCE_LENGTH}"
                --max_target_length "${MAX_TARGET_LENGTH}"
                --max_new_tokens "${MAX_NEW_TOKENS}"
                --router_type "${ROUTER_TYPE}"
                --srt_shrinkage "${SRT_SHRINKAGE}"
                --srt_profile "${SRT_PROFILE}"
                --srt_max_emb_samples "${SRT_MAX_EMB_SAMPLES}"
                --srt_K_components "${SRT_K_COMPONENTS}"
                --residual_lr "${RESIDUAL_LR}"
                --residual_epochs "${RESIDUAL_EPOCHS}"
                --lambda_anchor "${LAMBDA_ANCHOR}"
                --eta_boundary "${ETA_BOUNDARY}"
                --n_confident "${N_CONFIDENT}"
                --n_boundary "${N_BOUNDARY}"
                --use_srt_router
                --bf16
                --deepspeed "${DS_CONFIG}"
                --logging_steps 10
                --seed "${SEED}"
                --topology_k "${TOPOLOGY_K}"
                --energy_hidden "${ENERGY_HIDDEN}"
                --srt_load_path "${CUR_SAVED}"
            )
            [[ "${TRAIN_LORA_ONLY}" -eq 1 ]] && EVAL_CMD+=(--train_lora_only)
            [[ "${TOKENIZER_USE_FAST}" -eq 1 ]] && EVAL_CMD+=(--tokenizer_use_fast)
            if [[ "${TIL_DEGRADATION}" -eq 1 ]]; then
                EVAL_CMD+=(--til_degradation)
            else
                EVAL_CMD+=(--no_til_degradation)
            fi
            if [[ ${#AUTH_ARGS[@]} -gt 0 ]]; then
                EVAL_CMD+=("${AUTH_ARGS[@]}")
            fi
            if [[ ${#PREV_LORA_ARGS[@]} -gt 0 ]]; then
                EVAL_CMD+=("${PREV_LORA_ARGS[@]}")
            fi
            if [[ ${#MAX_EVAL_ARGS[@]} -gt 0 ]]; then
                EVAL_CMD+=("${MAX_EVAL_ARGS[@]}")
            fi
            if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
                EVAL_CMD+=("${EXTRA_ARGS[@]}")
            fi
            "${EVAL_CMD[@]}" 2>&1 | tee "${OUTPUT_DIR}/predict_only.log"
        fi

        if [[ -z "${PREVIOUS_LORA_PATHS}" ]]; then
            PREVIOUS_LORA_PATHS="${CUR_SAVED}"
        else
            PREVIOUS_LORA_PATHS="${PREVIOUS_LORA_PATHS},${CUR_SAVED}"
        fi
        PREV_SRT_PATH="${CUR_SAVED}"
        log "[RESUME] Task ${TASK_NUM}/${NUM_TASKS} ready -> ${CUR_SAVED}"
        continue
    fi
    if [[ "${SMART_RESUME}" -eq 1 && "${DRY_RUN}" -ne 1 ]]; then
        log "[RESUME] No complete checkpoint for task ${TASK_NUM}; training/retraining ${TASK_NAME}"
    fi

    ensure_arrival_embeddings "${TASK_ID}" "${TASK_NAME}"
    if [[ "${TBDPEN_EXPERT_OPT}" -eq 1 ]]; then
        CMD+=(--tbdpen_embedding_cache_origin "${CURRENT_EMBEDDING_CACHE_ORIGIN}")
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        printf '%q ' "${CMD[@]}"
        printf '\n'
    else
        log "[RUN] Launching deepspeed for ${TASK_NAME}"
        "${CMD[@]}" 2>&1 | tee "${OUTPUT_DIR}/train.log"
    fi

    if [[ "${DRY_RUN}" -ne 1 ]] && ! checkpoint_complete "${CUR_SAVED}"; then
        echo "[ERROR] Expected complete saved weights/router checkpoint not found: ${CUR_SAVED}" >&2
        exit 1
    fi

    if [[ -z "${PREVIOUS_LORA_PATHS}" ]]; then
        PREVIOUS_LORA_PATHS="${CUR_SAVED}"
    else
        PREVIOUS_LORA_PATHS="${PREVIOUS_LORA_PATHS},${CUR_SAVED}"
    fi
    PREV_SRT_PATH="${CUR_SAVED}"

    log "[DONE] Task ${TASK_NUM}/${NUM_TASKS}: saved -> ${CUR_SAVED}"
done

if [[ "${PHASE}" == "all" ]]; then
    log "[all] training complete → eval phase"
    run_eval_phase
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "Dry run complete."
    exit 0
fi

log "=================================================="
log "ALL ${NUM_TASKS} TRACE TASKS COMPLETE"
log "=================================================="

if [[ "${SKIP_CONTINUAL_PREDICT_AFTER_TRAIN}" -eq 1 ]]; then
    log "Save-only mode complete. Continual prediction/scoring was intentionally skipped."
    exit 0
fi
if [[ "${EVAL_CURRENT_TASK_ONLY_AFTER_TRAIN}" -eq 1 ]]; then
    log "Current-task-only test mode complete. Continual OP/BWT scoring was intentionally skipped."
    exit 0
fi

log "Computing TRACE OP/BWT summary ..."
"${PYTHON_BIN}" "${REPO_ROOT}/entrypoints/run_sepia_trace_llama_cl.py" \
    --score_only \
    --order "${ORDER_KEY}" \
    --task_order "${TASK_ORDER_STR}" \
    --prediction_dir "${PREDICTIONS_DIR}" \
    --score_output "${LOG_DIR}/${RUN_NAME}/trace_summary.json" || \
    echo "[WARN] TRACE scoring failed - check predictions/results-*.json" >&2

log "Done."
