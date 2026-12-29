#!/usr/bin/env bash
# =============================================================================
# T5 old_idea.md Option A — continual learning for all 4 orders.
#   T-BDPEN energy router (Contribution 1) + geometry-guided seq2seq loss
#   (Contribution 2). Frozen T5 encoder mean-pool embedding space.
#
# Self-contained clean rewrite: stock transformers T5 + custom multi-expert LoRA
# (no model fork, no cupy). The whole T5 pipeline lives inside sepia/TIL/t5_src.
#
# Orders:
#   superni_order1 | superni_order2  (15 SuperNI tasks, metric rougeL, 30 ep)
#   long_order3    | long_order4     (15 Long_Sequence tasks, exact_match, 10 ep)
#
# Usage:
#   bash scripts/run_t5_sepia_cl.sh --order superni_order1 --model google-t5/t5-large \
#        --data_dir ./data/CL_Benchmark --config configs/t5_sepia_defaults.env \
#        --run_name t5_sepia_superni_order1 --seed 42
# =============================================================================

set -euo pipefail

export WANDB_MODE=${WANDB_MODE:-offline}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-1}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # sepia/TIL
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Reads must land where the writes do, and T5_DIR was carrying two incompatible
# meanings: it is the WORKING DIRECTORY the runner is launched from (writes are
# the relative "outputs/logs_and_outputs/<run>/...", and the score step invokes
# the relative "src/sigroute/evaluation/metrics_cl.py"), yet it was also used as
# the artifact ROOT in the reads "${T5_DIR}/logs_and_outputs/<run>/...". Pointing
# it at <root>/outputs fixed the reads but broke the writes into
# <root>/outputs/outputs/... and made "src/..." unresolvable. Split the two:
# T5_DIR stays the repo root (cwd), RUN_ROOT names the artifact root.
T5_DIR="${T5_DIR:-${REPO_ROOT}}"           # cwd for the runner: src/ + entrypoints/ live here
RUN_ROOT="${RUN_ROOT:-${T5_DIR}/outputs}"  # artifact root: <RUN_ROOT>/logs_and_outputs/<run>/
T5_SRC="${REPO_ROOT}/src"          # clean self-contained T5 SEPIA pipeline
# Refactor leftover: the inputs moved under data/ but these three paths still
# pointed at the pre-refactor repo root, so the driver could not find a single
# task config in the shipped layout. Overridable now, and defaulting to where
# the data actually is.
T5_CONFIGS="${T5_CONFIGS:-${REPO_ROOT}/data/t5_configs}"  # per-task train/dev/test json
DEFAULT_CONFIG="${REPO_ROOT}/configs/t5_sepia_defaults.env"

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }

# ── args ──
ORDER="order1"; MODEL=""; DATA_DIR=""; CONFIG_PATH=""; RUN_NAME=""; DRY_RUN=0; TURN=""; CLI_SEED=""
EXPERT_RUN=""; ROUTER_RUN=""; EVAL_RUN=""; PREDICTION_CACHE_DIR=""
STRICT_EVAL_SOURCES=0; ABLATION_NAME=""
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0}"; SKIP_EXTRACT=0; EVAL_EVERY="${EVAL_EVERY:-1}"; PHASE="${PHASE:-all}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDER="$2"; shift 2 ;;
        --model|--model_name_or_path) MODEL="$2"; shift 2 ;;
        --data_dir) DATA_DIR="$2"; shift 2 ;;
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --run_name) RUN_NAME="$2"; shift 2 ;;
        --seed) CLI_SEED="$2"; shift 2 ;;
        --expert_run) EXPERT_RUN="$2"; shift 2 ;;
        --router_run) ROUTER_RUN="$2"; shift 2 ;;
        --eval_run) EVAL_RUN="$2"; shift 2 ;;
        --prediction_cache_dir) PREDICTION_CACHE_DIR="$2"; shift 2 ;;
        --strict_eval_sources) STRICT_EVAL_SOURCES=1; shift ;;
        --ablation_name) ABLATION_NAME="$2"; shift 2 ;;
        --turn) TURN="$2"; shift 2 ;;
        --gpu_ids|--cuda) GPU_IDS="$2"; shift 2 ;;
        --phase) PHASE="$2"; shift 2 ;;             # extract | train | eval | all (default all)
        --eval_every) EVAL_EVERY="$2"; shift 2 ;;   # dev eval once every N epochs (0=off)
        --skip_extract) SKIP_EXTRACT=1; shift ;;
        --dry_run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1" >&2; exit 2 ;;
    esac
done

[[ -z "${CONFIG_PATH}" && -f "${DEFAULT_CONFIG}" ]] && CONFIG_PATH="${DEFAULT_CONFIG}"
CLI_DATA_DIR="${DATA_DIR}"
if [[ -n "${CONFIG_PATH}" ]]; then
    [[ -f "${CONFIG_PATH}" ]] || { echo "[ERROR] config not found: ${CONFIG_PATH}" >&2; exit 1; }
    # shellcheck source=/dev/null
    source "${CONFIG_PATH}"
fi
[[ -n "${CLI_DATA_DIR}" ]] && DATA_DIR="${CLI_DATA_DIR}"
[[ -n "${CLI_SEED}" ]] && SEED="${CLI_SEED}"

: "${MODEL_NAME_OR_PATH:=google-t5/t5-large}"
[[ -n "${MODEL}" ]] && MODEL_NAME_OR_PATH="${MODEL}"
: "${DATA_DIR:=${REPO_ROOT}/data/CL_Benchmark}"
: "${LEARNING_RATE:=0.0003}"; : "${LR_SCHEDULER_TYPE:=constant}"; : "${WARMUP_STEPS:=0}"
: "${LORA_ALPHA:=32}"; : "${LORA_DROPOUT:=0.0}"   # LORA_R set per-benchmark after order resolution
: "${MAX_SOURCE_LENGTH:=512}"; : "${MAX_TARGET_LENGTH:=50}"; : "${GENERATION_MAX_LENGTH:=50}"
: "${SUPERNI_EPOCHS:=30}"; : "${LONG_EPOCHS:=10}"
: "${SRT_MAX_EMB_SAMPLES:=500}"
: "${SEED:=42}"
# One run seed controls both expert training and every stochastic router step.
# An explicit router seed remains available only for a deliberate control.
export TBDPEN_T5_ROUTER_SEED="${TBDPEN_T5_ROUTER_SEED:-${SEED}}"

# ── order resolution ──
case "${ORDER}" in
    superni_order1|sni1)
        BENCHMARK="SuperNI"; METRIC="eval_rougeL"; EPOCHS="${SUPERNI_EPOCHS}"
        CONFIG_BASE="${T5_CONFIGS}/gen_script_superni_order1_t5_configs"
        GEN_DATA="generated_data/lora_gen_superni_t5"
        TASK_ORDER=(task1572_samsum_summary task363_sst2_polarity_classification task1290_xsum_summarization task181_outcome_extraction task002_quoref_answer_generation task1510_evalution_relation_extraction task639_multi_woz_user_utterance_generation task1729_personachat_generate_next task073_commonsenseqa_answer_generation task1590_diplomacy_text_generation task748_glucose_reverse_cause_event_detection task511_reddit_tifu_long_text_summarization task591_sciq_answer_generation task1687_sentiment140_classification task875_emotion_classification) ;;
    superni_order2|sni2)
        BENCHMARK="SuperNI"; METRIC="eval_rougeL"; EPOCHS="${SUPERNI_EPOCHS}"
        CONFIG_BASE="${T5_CONFIGS}/gen_script_superni_order2_t5_configs"
        GEN_DATA="generated_data/lora_gen_superni_t5"
        TASK_ORDER=(task748_glucose_reverse_cause_event_detection task073_commonsenseqa_answer_generation task1590_diplomacy_text_generation task639_multi_woz_user_utterance_generation task1572_samsum_summary task1687_sentiment140_classification task591_sciq_answer_generation task363_sst2_polarity_classification task1510_evalution_relation_extraction task1729_personachat_generate_next task181_outcome_extraction task511_reddit_tifu_long_text_summarization task002_quoref_answer_generation task1290_xsum_summarization task875_emotion_classification) ;;
    long_order3|lo3)
        BENCHMARK="Long_Sequence"; METRIC="eval_exact_match"; EPOCHS="${LONG_EPOCHS}"
        CONFIG_BASE="${T5_CONFIGS}/gen_script_long_order3_t5_configs"
        GEN_DATA="generated_data/lora_gen_long_t5"
        TASK_ORDER=(yelp amazon mnli cb copa qqp rte imdb sst2 dbpedia agnews yahoo multirc boolq wic) ;;
    long_order4|lo4)
        BENCHMARK="Long_Sequence"; METRIC="eval_exact_match"; EPOCHS="${LONG_EPOCHS}"
        CONFIG_BASE="${T5_CONFIGS}/gen_script_long_order4_t5_configs"
        GEN_DATA="generated_data/lora_gen_long_t5"
        TASK_ORDER=(mnli cb wic copa qqp boolq rte imdb yelp amazon sst2 dbpedia agnews multirc yahoo) ;;
    *) echo "[ERROR] Unknown order: ${ORDER} (superni_order1|superni_order2|long_order3|long_order4)" >&2; exit 1 ;;
esac

# LoRA rank follows the GainLoRA baseline per benchmark (fair comparison):
#   SuperNI → r=4, Long_Sequence → r=8. A config/CLI LORA_R (if set) still wins.
if [[ "${BENCHMARK}" == "Long_Sequence" ]]; then
    : "${LORA_R:=8}"
else
    : "${LORA_R:=4}"
fi

[[ -z "${RUN_NAME}" ]] && RUN_NAME="t5_sepia_${ORDER}"
# --turn N is only an optional directory suffix.  Independent repetitions must
# use different SEED values; repeating one seed is not counted as a new seed.
[[ -n "${TURN}" ]] && RUN_NAME="${RUN_NAME}_turn${TURN}"
EXPERT_RUN="${EXPERT_RUN:-${RUN_NAME}}"
ROUTER_RUN="${ROUTER_RUN:-${RUN_NAME}}"
EVAL_RUN="${EVAL_RUN:-${RUN_NAME}}"
# A generation cache belongs to an expert bank, not to a router. Crossed evals
# therefore share only the cache of the selected expert source. The legacy path
# remains unchanged when all three run names are identical.
if [[ -z "${PREDICTION_CACHE_DIR}" && "${EXPERT_RUN}" != "${EVAL_RUN}" ]]; then
    PREDICTION_CACHE_DIR="${RUN_ROOT}/logs_and_outputs/${EXPERT_RUN}/outputs/pred_cache"
fi
TASK_ORDER_STR=$(IFS=','; echo "${TASK_ORDER[*]}")
NUM_TASKS=${#TASK_ORDER[@]}
MODEL_SHORT="${MODEL_NAME_OR_PATH##*/}"
EMB_ROOT="${EMB_ROOT:-${REPO_ROOT}/data/embeddings_t5}"   # <root>/<model_short>/<benchmark>/<task>/<split>.npz
export TBDPEN_T5_EMBEDDING_DIR="${EMB_ROOT}/${MODEL_SHORT}"
export TBDPEN_T5_EVAL_EVERY="${EVAL_EVERY}"   # dev eval cadence (epochs); 0 disables eval
export TBDPEN_T5_DR_SCHEMA_ROOT="${DATA_DIR}/${BENCHMARK}"   # DR-v2: schema (train targets) của task cũ
RUNNER="${REPO_ROOT}/entrypoints/run_t5_sepia_cl.py"
ABLATION_VALIDATOR="${REPO_ROOT}/src/sigroute/ablation/provenance.py"

# ── GPU tier → batch sizes (mirrors gen_script) ──
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 16000)
# Auto micro-batch by VRAM; EFFECTIVE batch kept constant (SuperNI=16, Long_Seq=32) so
# LR/dynamics are unchanged — bigger BSZ just uses more VRAM for fewer, faster steps.
# Override anything by exporting BSZ / GA / EVAL_BSZ (env or config).
if [[ "${BENCHMARK}" == "SuperNI" ]]; then
    if   [[ "$GPU_MEM" -lt 20000 ]]; then : "${BSZ:=1}";  : "${GA:=16}"; : "${EVAL_BSZ:=4}"
    elif [[ "$GPU_MEM" -lt 50000 ]]; then : "${BSZ:=2}";  : "${GA:=8}";  : "${EVAL_BSZ:=16}"
    elif [[ "$GPU_MEM" -lt 80000 ]]; then : "${BSZ:=4}";  : "${GA:=4}";  : "${EVAL_BSZ:=32}"
    else                                   : "${BSZ:=8}";  : "${GA:=2}";  : "${EVAL_BSZ:=64}"; fi
else
    if   [[ "$GPU_MEM" -lt 20000 ]]; then : "${BSZ:=4}";  : "${GA:=8}";  : "${EVAL_BSZ:=16}"
    elif [[ "$GPU_MEM" -lt 50000 ]]; then : "${BSZ:=8}";  : "${GA:=4}";  : "${EVAL_BSZ:=64}"
    elif [[ "$GPU_MEM" -lt 80000 ]]; then : "${BSZ:=16}"; : "${GA:=2}";  : "${EVAL_BSZ:=128}"
    else                                   : "${BSZ:=32}"; : "${GA:=1}";  : "${EVAL_BSZ:=192}"; fi
fi

log "=================================================="
log "T5 SEPIA main method — ${ORDER} (${NUM_TASKS} tasks, ${BENCHMARK})"
log "MODEL:    ${MODEL_NAME_OR_PATH}"
log "DATA:     ${DATA_DIR}"
log "RUN_NAME: ${RUN_NAME}  METRIC: ${METRIC}  EPOCHS: ${EPOCHS}"
if [[ "${EXPERT_RUN}" != "${RUN_NAME}" || "${ROUTER_RUN}" != "${RUN_NAME}" || "${EVAL_RUN}" != "${RUN_NAME}" ]]; then
    log "SOURCES:  expert=${EXPERT_RUN} router=${ROUTER_RUN} eval=${EVAL_RUN}"
fi
[[ -n "${ABLATION_NAME}" ]] && log "ABLATION: ${ABLATION_NAME} (DR=${TBDPEN_T5_DIRECTED_RECLAIM:-0})"
[[ -n "${TURN}" ]] && log "TURN: run #${TURN} (directory suffix only; seed=${SEED})"
log "EMB_DIR:  ${TBDPEN_T5_EMBEDDING_DIR}"
log "GAINLORA:  lora_r=${LORA_R}, alpha=${LORA_ALPHA}, dropout=${LORA_DROPOUT}, lr=${LEARNING_RATE}, scheduler=${LR_SCHEDULER_TYPE}, warmup=${WARMUP_STEPS}"
log "SEED:      run=${SEED}, router=${TBDPEN_T5_ROUTER_SEED}"
log "GEO:      K=${TBDPEN_T5_K} topo=${TBDPEN_T5_TOPOLOGY_K} til_degrad=${TBDPEN_T5_TIL_DEGRADATION} lora+=${TBDPEN_T5_LORA_PLUS}"
log "BATCH:    bsz=${BSZ} ga=${GA} eval=${EVAL_BSZ}  (GPU ${GPU_MEM}MB)  dev-eval every ${EVAL_EVERY} ep"
log "=================================================="

# ── Seed provenance guard ────────────────────────────────────────────────────
# The legacy smart-skip below keys off checkpoint PRESENCE only (see the train
# skip and the .eval_done skip), so rerunning the same --run_name with a
# different --seed would silently reuse the previous seed's experts and
# predictions while final_results.json reports the newly requested seed — an
# undetectable false-independent run. Pin the seed to the run directory on
# first use and refuse a mismatch. Behavior is unchanged whenever the seed is
# unchanged; the ablation path keeps its own stricter manifest validation.
RUN_SEED_MARKER="${RUN_ROOT}/logs_and_outputs/${RUN_NAME}/.run_seed"
# --dry_run must not mutate the tree: creating the run dir and pinning the seed
# here meant a mere preview claimed the run_name, so a later REAL run at another
# seed was refused although nothing had ever been trained. Only a real run pins.
if [[ "${DRY_RUN}" != "1" ]]; then mkdir -p "$(dirname "${RUN_SEED_MARKER}")"; fi
if [[ -f "${RUN_SEED_MARKER}" ]]; then
    RECORDED_SEED="$(cat "${RUN_SEED_MARKER}" 2>/dev/null || echo '')"
    if [[ -n "${RECORDED_SEED}" && "${RECORDED_SEED}" != "${SEED}" ]]; then
        echo "[ERROR] run_name '${RUN_NAME}' was created with seed ${RECORDED_SEED}, but this run requests seed ${SEED}." >&2
        echo "[ERROR] Smart-skip would silently reuse the seed-${RECORDED_SEED} artifacts. Use one run_name per seed (e.g. '${RUN_NAME%_s*}_s${SEED}')." >&2
        exit 1
    fi
else
    if ls "${RUN_ROOT}/logs_and_outputs/${RUN_NAME}"/outputs/*/saved_weights/lora_weights_A.pt >/dev/null 2>&1; then
        log "WARNING: '${RUN_NAME}' has checkpoints but no seed marker; assuming seed ${SEED}. If they came from another seed, use a distinct --run_name."
    fi
    # pin the seed only on a real run (see the --dry_run note above)
    if [[ "${DRY_RUN}" != "1" ]]; then printf '%s\n' "${SEED}" > "${RUN_SEED_MARKER}"; fi
fi

run_cmd() { if [[ "$DRY_RUN" == "1" ]]; then printf '%q ' "$@"; printf '\n'; else "$@"; fi; }

# ── Phase EXTRACT: frozen T5 encoder embeddings ──
# Training depends on current-task geometry. A train-only invocation therefore
# performs the same cache preflight and extracts when any task is missing.
if [[ "${PHASE}" == "extract" || "${PHASE}" == "train" || "${PHASE}" == "all" ]]; then
    EMBEDDINGS_COMPLETE=1
    for TASK in "${TASK_ORDER[@]}"; do
        if [[ ! -f "${TBDPEN_T5_EMBEDDING_DIR}/${BENCHMARK}/${TASK}/train.npz" ]]; then
            EMBEDDINGS_COMPLETE=0
            log "[extract] missing: ${BENCHMARK}/${TASK}/train.npz"
            break
        fi
    done
    if [[ "${SKIP_EXTRACT}" -eq 1 ]]; then
        log "[extract] --skip_extract set; skipping"
    elif [[ "${EMBEDDINGS_COMPLETE}" -eq 1 ]]; then
        log "[extract] all ${NUM_TASKS} task embeddings present at ${TBDPEN_T5_EMBEDDING_DIR}/${BENCHMARK}; skipping"
    else
        log "[extract] extracting T5 encoder embeddings (${BENCHMARK}) -> ${EMB_ROOT}"
        run_cmd env CUDA_VISIBLE_DEVICES="${GPU_IDS}" python \
            "${REPO_ROOT}/src/sigroute/embeddings/extract_t5.py" \
            --model "${MODEL_NAME_OR_PATH}" --data_root "${DATA_DIR}" \
            --output_dir "${EMB_ROOT}" --benchmarks "${BENCHMARK}" \
            --max_length "${MAX_SOURCE_LENGTH}"
    fi
fi

# ── Phase TRAIN: continual loop — train expert + fit router per round (NO eval) ──
if [[ "${PHASE}" == "train" || "${PHASE}" == "all" ]]; then
    log "[train] continual training — ${NUM_TASKS} tasks (no eval in this phase)"
    PREV_LORA=""; PREV_SAVED=""
    for ((i=0; i<NUM_TASKS; i++)); do
        TASK="${TASK_ORDER[$i]}"; N=$((i+1))
        OUT="outputs/logs_and_outputs/${RUN_NAME}/outputs/${N}-${TASK}"
        CUR_SAVED="${T5_DIR}/${OUT}/saved_weights"
        SEEN=("${TASK_ORDER[@]:0:$N}")                   # geometry = SEEN only → no future leakage
        export TBDPEN_T5_GEOMETRY_TASKS="$(IFS=','; echo "${SEEN[*]}")"
        TRAIN_ROUTER_SAVED=""
        if [[ "$i" -gt 0 ]]; then
            PREV_TASK="${TASK_ORDER[$((i-1))]}"
            TRAIN_ROUTER_SAVED="${RUN_ROOT}/logs_and_outputs/${ROUTER_RUN}/outputs/${i}-${PREV_TASK}/saved_weights"
        fi
        if [[ -f "${CUR_SAVED}/lora_weights_A.pt" && -f "${CUR_SAVED}/lora_weights_B.pt" \
              && -f "${CUR_SAVED}/tbdpen_energy.pt" ]]; then
            if [[ -z "${ABLATION_NAME}" ]]; then
                # Preserve the ordinary runner's legacy smart-skip verbatim.
                log "── [train] TASK ${N}/${NUM_TASKS}: ${TASK} — already trained (saved_weights present), SKIP ──"
            elif [[ -f "${CUR_SAVED}/tbdpen_stats.npz" && -f "${CUR_SAVED}/ablation_manifest.json" ]]; then
                VALIDATE_TRAIN=( python "${ABLATION_VALIDATOR}" train
                    --manifest "${CUR_SAVED}/ablation_manifest.json"
                    --ablation "${ABLATION_NAME}" --model "${MODEL_NAME_OR_PATH}"
                    --lora-r "${LORA_R}" --lora-alpha "${LORA_ALPHA}" --lora-dropout "${LORA_DROPOUT}" \
                    --seed "${SEED:-42}" --task "${TASK}" --task-prefix "$(IFS=','; echo "${SEEN[*]}")" \
                    --srt-max-emb-samples "${SRT_MAX_EMB_SAMPLES}"
                    --train-bsz "${BSZ}" --eval-bsz "${EVAL_BSZ}" --grad-accum "${GA}"
                    --learning-rate "${LEARNING_RATE}" --epochs "${EPOCHS}"
                    --lr-scheduler "${LR_SCHEDULER_TYPE}" --warmup-steps "${WARMUP_STEPS}"
                    --max-source-length "${MAX_SOURCE_LENGTH}" --max-target-length "${MAX_TARGET_LENGTH}"
                    --generation-max-length "${GENERATION_MAX_LENGTH}"
                    --bf16 "${BF16:-0}" --gradient-checkpointing "${GRAD_CKPT:-0}"
                )
                [[ -n "${TRAIN_ROUTER_SAVED}" ]] && VALIDATE_TRAIN+=( --router-source "${TRAIN_ROUTER_SAVED}" )
                "${VALIDATE_TRAIN[@]}"
                log "── [train] TASK ${N}/${NUM_TASKS}: ${TASK} — compatible ablation artifact, SKIP ──"
            elif [[ "${ABLATION_NAME}" == "expert_full" && "${T5_ABLATION_ALLOW_LEGACY_FULL:-0}" == "1" \
                    && -f "${CUR_SAVED}/tbdpen_stats.npz" \
                    && $(wc -c < "${CUR_SAVED}/lora_weights_A.pt") -ge 256 \
                    && $(wc -c < "${CUR_SAVED}/lora_weights_B.pt") -ge 256 \
                    && $(wc -c < "${CUR_SAVED}/tbdpen_stats.npz") -ge 256 \
                    && $(wc -c < "${CUR_SAVED}/tbdpen_energy.pt") -ge 256 ]]; then
                log "[WARN] reusing legacy Full artifact without provenance manifest: ${CUR_SAVED}"
                log "── [train] TASK ${N}/${NUM_TASKS}: ${TASK} — manually allowed legacy Full, SKIP ──"
            else
                echo "[ERROR] existing ablation checkpoint is incomplete or lacks compatible provenance: ${CUR_SAVED}" >&2
                echo "        use a new --run_name; legacy Full requires explicit --allow-legacy-full" >&2
                exit 1
            fi
        else
            if [[ -n "${ABLATION_NAME}" && -f "${CUR_SAVED}/ablation_manifest.json" ]]; then
                echo "[ERROR] incomplete ablation artifact exists at ${CUR_SAVED}; use a new run name or inspect it" >&2
                exit 1
            fi
            log ""; log "── [train] TASK ${N}/${NUM_TASKS}: ${TASK} ──"
            CMD=( python "${RUNNER}"
                --do_train --predict_with_generate
                --model_name_or_path "${MODEL_NAME_OR_PATH}" --data_dir "${DATA_DIR}"
                --task_order "${TASK_ORDER_STR}" --task_config_dir "${CONFIG_BASE}/${TASK}"
                --output_dir "${OUT}"
                --per_device_train_batch_size "${BSZ}" --per_device_eval_batch_size "${EVAL_BSZ}"
                --gradient_accumulation_steps "${GA}" --learning_rate "${LEARNING_RATE}"
                --num_train_epochs "${EPOCHS}" --run_name "${RUN_NAME}"
                --seed "${SEED:-42}"
                --max_source_length "${MAX_SOURCE_LENGTH}" --max_target_length "${MAX_TARGET_LENGTH}"
                --generation_max_length "${GENERATION_MAX_LENGTH}"
                --lr_scheduler_type "${LR_SCHEDULER_TYPE}" --warmup_steps "${WARMUP_STEPS}"
                --logging_strategy steps --logging_steps 10
                --eval_strategy epoch --save_strategy no --report_to none
                --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" --lora_dropout "${LORA_DROPOUT}"
                --srt_max_emb_samples "${SRT_MAX_EMB_SAMPLES}"
            )
            if [[ "$i" -gt 0 ]]; then
                if [[ "${DRY_RUN}" != "1" ]]; then
                    [[ -f "${TRAIN_ROUTER_SAVED}/tbdpen_stats.npz" && -f "${TRAIN_ROUTER_SAVED}/tbdpen_energy.pt" ]] || {
                        echo "[ERROR] training router source missing for task ${N}: ${TRAIN_ROUTER_SAVED}" >&2; exit 1;
                    }
                fi
                CMD+=( --previous_lora_path "${PREV_LORA}" --srt_load_path "${TRAIN_ROUTER_SAVED}" )
            fi
            [[ -n "${ABLATION_NAME}" ]] && CMD+=( --ablation_name "${ABLATION_NAME}" )
            # opt-in mem savers cho model lớn (t5-3b/XL trên GPU nhỏ). fp32 giữ (t5 gốc NaN ở fp16).
            [[ "${GRAD_CKPT:-0}" -eq 1 ]] && CMD+=( --gradient_checkpointing )
            [[ "${BF16:-0}" -eq 1 ]] && CMD+=( --bf16 )
            if [[ "$DRY_RUN" == "1" ]]; then
                ( cd "${T5_DIR}" && CUDA_VISIBLE_DEVICES="${GPU_IDS}" printf '%q ' "${CMD[@]}"; printf '\n' )
            else
                ( cd "${T5_DIR}" && mkdir -p "${OUT}" && CUDA_VISIBLE_DEVICES="${GPU_IDS}" "${CMD[@]}" 2>&1 | tee "${OUT}/train.log" )
                rm -rf "${T5_DIR}/${OUT}"/checkpoint-* 2>/dev/null || true
            fi
        fi
        PREV_LORA="${PREV_LORA:+${PREV_LORA},}${CUR_SAVED}"   # always: later rounds load this expert
        PREV_SAVED="${CUR_SAVED}"
    done
fi

# ── Phase EVAL: PURE continual eval — load experts + router_i → route → infer cached (NO training) ──
if [[ "${PHASE}" == "eval" || "${PHASE}" == "all" ]]; then
    log "[eval] continual evaluation — ${NUM_TASKS} rounds (pure inference, no training)"
    log "[eval] expert=${EXPERT_RUN} router=${ROUTER_RUN} output=${EVAL_RUN}"
    PREV_LORA=""
    for ((i=0; i<NUM_TASKS; i++)); do
        TASK="${TASK_ORDER[$i]}"; N=$((i+1))
        OUT="outputs/logs_and_outputs/${EVAL_RUN}/outputs/${N}-${TASK}"
        EXPERT_SAVED="${RUN_ROOT}/logs_and_outputs/${EXPERT_RUN}/outputs/${N}-${TASK}/saved_weights"
        ROUTER_SAVED="${RUN_ROOT}/logs_and_outputs/${ROUTER_RUN}/outputs/${N}-${TASK}/saved_weights"
        SEEN=("${TASK_ORDER[@]:0:$N}")
        SEEN_STR="$(IFS=','; echo "${SEEN[*]}")"
        CACHE_FOR_ROUND="${PREDICTION_CACHE_DIR:-${RUN_ROOT}/logs_and_outputs/${EVAL_RUN}/outputs/pred_cache}"
        EVAL_CAN_SKIP=0
        if [[ -f "${T5_DIR}/${OUT}/.eval_done" ]]; then
            if [[ "${STRICT_EVAL_SOURCES}" -eq 0 && -z "${ABLATION_NAME}" ]]; then
                EVAL_CAN_SKIP=1
            elif [[ -f "${T5_DIR}/${OUT}/evaluation_sources.json" ]]; then
                env TBDPEN_T5_GEO_LOSS=0 python "${ABLATION_VALIDATOR}" eval \
                    --manifest "${T5_DIR}/${OUT}/evaluation_sources.json" \
                    --ablation "${ABLATION_NAME}" --model "${MODEL_NAME_OR_PATH}" \
                    --lora-r "${LORA_R}" --lora-alpha "${LORA_ALPHA}" --lora-dropout "${LORA_DROPOUT}" \
                    --seed "${SEED:-42}" --task "${TASK}" \
                    --task-prefix "${SEEN_STR}" --previous-experts "${PREV_LORA}" \
                    --current-expert "${EXPERT_SAVED}" --router "${ROUTER_SAVED}" \
                    --prediction-cache "${CACHE_FOR_ROUND}" --eval-bsz "${EVAL_BSZ}" \
                    --max-source-length "${MAX_SOURCE_LENGTH}" --max-target-length "${MAX_TARGET_LENGTH}" \
                    --generation-max-length "${GENERATION_MAX_LENGTH}"
                EVAL_CAN_SKIP=1
            else
                log "[eval] stale legacy .eval_done has no provenance; re-evaluating round ${N}"
            fi
        fi
        if [[ "${EVAL_CAN_SKIP}" -eq 1 ]]; then
            log "── [eval] ROUND ${N}/${NUM_TASKS}: ${TASK} — compatible result, SKIP ──"
        else
            log ""; log "── [eval] ROUND ${N}/${NUM_TASKS}: ${TASK} ──"
            if [[ "${DRY_RUN}" != "1" ]]; then
                [[ -f "${EXPERT_SAVED}/lora_weights_A.pt" && -f "${EXPERT_SAVED}/lora_weights_B.pt" ]] || {
                    echo "[ERROR] expert checkpoint missing for round ${N}: ${EXPERT_SAVED}" >&2; exit 1;
                }
                [[ -f "${ROUTER_SAVED}/tbdpen_stats.npz" && -f "${ROUTER_SAVED}/tbdpen_energy.pt" ]] || {
                    echo "[ERROR] router checkpoint missing for round ${N}: ${ROUTER_SAVED}" >&2; exit 1;
                }
            fi
            # GEO_LOSS=0 → trainer only LOADS router_i (no topology re-fit); current expert loaded, not trained
            CMD=( env TBDPEN_T5_GEO_LOSS=0 python "${RUNNER}"
                --do_predict --predict_with_generate
                --model_name_or_path "${MODEL_NAME_OR_PATH}" --data_dir "${DATA_DIR}"
                --task_order "${TASK_ORDER_STR}" --task_config_dir "${CONFIG_BASE}/${TASK}"
                --output_dir "${OUT}" --run_name "${EVAL_RUN}"
                --seed "${SEED:-42}"
                --per_device_eval_batch_size "${EVAL_BSZ}"
                --max_source_length "${MAX_SOURCE_LENGTH}" --max_target_length "${MAX_TARGET_LENGTH}"
                --generation_max_length "${GENERATION_MAX_LENGTH}" --report_to none
                --lora_r "${LORA_R}" --lora_alpha "${LORA_ALPHA}" --lora_dropout "${LORA_DROPOUT}"
                --current_lora_path "${EXPERT_SAVED}" --srt_load_path "${ROUTER_SAVED}"
            )
            [[ "$i" -gt 0 ]] && CMD+=( --previous_lora_path "${PREV_LORA}" )
            [[ -n "${PREDICTION_CACHE_DIR}" ]] && CMD+=( --prediction_cache_dir "${PREDICTION_CACHE_DIR}" )
            [[ "${STRICT_EVAL_SOURCES}" -eq 1 ]] && CMD+=( --strict_eval_sources )
            [[ -n "${ABLATION_NAME}" ]] && CMD+=( --ablation_name "${ABLATION_NAME}" )
            if [[ "$DRY_RUN" == "1" ]]; then
                ( cd "${T5_DIR}" && CUDA_VISIBLE_DEVICES="${GPU_IDS}" printf '%q ' "${CMD[@]}"; printf '\n' )
            else
                ( cd "${T5_DIR}" && mkdir -p "${OUT}" && CUDA_VISIBLE_DEVICES="${GPU_IDS}" "${CMD[@]}" 2>&1 | tee "${OUT}/eval.log" )
            fi
        fi
        PREV_LORA="${PREV_LORA:+${PREV_LORA},}${EXPERT_SAVED}"   # always: later rounds load this expert
    done
    if [[ "$DRY_RUN" != "1" ]]; then
        if [[ "${STRICT_EVAL_SOURCES}" -eq 1 || -n "${ABLATION_NAME}" ]]; then
            if ! ( cd "${T5_DIR}" && python src/sigroute/evaluation/metrics_cl.py "${EVAL_RUN}" "${EVAL_RUN}" --metric "${METRIC}" ); then
                echo "[ERROR] score.py failed — check outputs/logs_and_outputs/${EVAL_RUN}" >&2
                exit 1
            fi
        else
            if ! ( cd "${T5_DIR}" && python src/sigroute/evaluation/metrics_cl.py "${EVAL_RUN}" "${EVAL_RUN}" ); then
                echo "[ERROR] score.py failed — check outputs/logs_and_outputs/${EVAL_RUN}" >&2
                exit 1
            fi
        fi
    fi
fi

log ""; log "=================================================="
log "DONE (phase=${PHASE})"
log "=================================================="

# End every completed eval invocation with one compact, copy-ready result
# block.  score.py computes the same legacy Cl/Fgt values and stores their
# paper aliases AP/FT in final_results.json; this section only prints them.
if [[ "${DRY_RUN}" != "1" && ( "${PHASE}" == "eval" || "${PHASE}" == "all" ) ]]; then
    FINAL_RESULTS_PATH="${RUN_ROOT}/logs_and_outputs/${EVAL_RUN}/final_results.json"
    if [[ -f "${FINAL_RESULTS_PATH}" ]]; then
        python - "${FINAL_RESULTS_PATH}" "${ORDER}" "${SEED:-42}" <<'PY'
import json
import sys

path, order, seed = sys.argv[1:]
r = json.load(open(path, encoding="utf-8"))
benchmark = "SuperNI" if order.startswith("superni") else "Long Sequence"
print("===== FINAL_RESULTS =====")
print(
    f"benchmark={benchmark} order={order} seed={seed} "
    f"completed={str(bool(r['completed'])).lower()}"
)
print(f"AP={r['AP']:.6f} FT={r['FT']:.6f} FWT={r['FWT']:.6f} BWT={r['BWT']:.6f}")
print("FINAL_RESULTS_JSON=" + json.dumps({
    "benchmark": benchmark,
    "order": order,
    "seed": int(seed),
    **r,
}, ensure_ascii=False, separators=(",", ":")))
print("===== END_FINAL_RESULTS =====")
PY
    else
        echo "[ERROR] final scoring artifact missing: ${FINAL_RESULTS_PATH}" >&2
        exit 1
    fi
fi
