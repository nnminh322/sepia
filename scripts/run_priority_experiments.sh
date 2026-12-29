#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Refactor leftover: benchmark moved to <root>/data/CL_Benchmark.
CL_DATA="${CL_DATA:-${REPO_ROOT}/data/CL_Benchmark}"
TRACE_DATA="${TRACE_DATA:-}"
T5_CFG="${T5_CFG:-${REPO_ROOT}/configs/t5_sepia_defaults.env}"
TRACE_CFG="${TRACE_CFG:-${REPO_ROOT}/configs/trace_sigroute_strict_defaults.env}"
# Refactor leftover: <root>/embeddings does not exist; the shared Llama-2-7b
# TRACE cache (<task>/train.npz + embedding_run_config.json) lives here.
TRACE_EMBEDDINGS="${TRACE_EMBEDDINGS:-${REPO_ROOT}/data/embeddings_trace/llama2-7b}"
M_T5L="${M_T5L:-google-t5/t5-large}"
M_L27B="${M_L27B:-meta-llama/Llama-2-7b-chat-hf}"

# Keep the TRACE protocol fixed to the processed 5000-example dataset, but do
# not assume where Kaggle mounted it. An explicit TRACE_DATA always wins.
if [[ -z "${TRACE_DATA}" ]]; then
  for candidate in \
    "${REPO_ROOT}/data/TRACE-Benchmark/LLM-CL-Benchmark_5000" \
    "/kaggle/working/TRACE-Benchmark/LLM-CL-Benchmark_5000" \
    "/kaggle/input/TRACE-Benchmark/LLM-CL-Benchmark_5000"; do
    if [[ -d "${candidate}" ]]; then
      TRACE_DATA="${candidate}"
      break
    fi
  done
fi
if [[ -z "${TRACE_DATA}" && -d /kaggle ]]; then
  TRACE_DATA="$(find /kaggle/working /kaggle/input -type d -name LLM-CL-Benchmark_5000 -print -quit 2>/dev/null || true)"
fi
# Refactor leftover: TRACE-Benchmark moved under <root>/data/ (both here and in
# the candidate probe above).
TRACE_DATA="${TRACE_DATA:-${REPO_ROOT}/data/TRACE-Benchmark/LLM-CL-Benchmark_5000}"

case "${MODE}" in
  t5)
    order="${2:-}"
    seed="${3:-}"
    phase="${4:-all}"
    if [[ -z "${order}" || -z "${seed}" ]]; then
      printf 'Usage: !bash scripts/run_priority_experiments.sh t5 {superni_order1|superni_order2|long_order3|long_order4} {42|43|7} [train|eval|all]\n' >&2
      exit 2
    fi
    if [[ "${phase}" != train && "${phase}" != eval && "${phase}" != all ]]; then
      printf '[ERROR] T5 phase must be train, eval, or all; got %s\n' "${phase}" >&2
      exit 2
    fi
    run="sigroute_t5l_${order}_gainlora_s${seed}"
    # Lock the complete method protocol. These are the ordinary config defaults,
    # made explicit so inherited shell variables cannot unmatch Full/Off/KD.
    T5_FULL_ENV=(env
      SEED="${seed}" BSZ=16 GA=2 EVAL_EVERY=1 BF16=0 GRAD_CKPT=0
      TBDPEN_T5_K=5 TBDPEN_T5_TOPOLOGY_K=8 TBDPEN_T5_TIL_DEGRADATION=0
      TBDPEN_T5_SHRINKAGE=ss_diag TBDPEN_T5_SCORE=student_t TBDPEN_T5_ROUTER_MODE=copula TBDPEN_T5_COPULA_RANK=8
      TBDPEN_T5_GEO_LOSS=1 TBDPEN_T5_RARITY_GAMMA=0.6
      TBDPEN_T5_RARITY_MIN=0.5 TBDPEN_T5_RARITY_MAX=3.0
      TBDPEN_T5_BOUNDARY_LAMBDA=1.0 TBDPEN_T5_WEIGHT_MIN=0.5
      TBDPEN_T5_WEIGHT_MAX=3.0 TBDPEN_T5_WEIGHT_STRENGTH=0.5
      TBDPEN_T5_NORMALIZE_WEIGHTS=1 TBDPEN_T5_LABEL_SMOOTHING=0.05
      TBDPEN_T5_COMPONENT_ENTROPY=1 TBDPEN_T5_LORA_PLUS=1
      TBDPEN_T5_LORA_PLUS_RATIO=8.0 TBDPEN_T5_LORA_PLUS_LR_A=0.0003
      TBDPEN_T5_LORA_PLUS_LR_B=0.0024 TBDPEN_T5_ENERGY_HIDDEN=128
      TBDPEN_T5_RESIDUAL_LR=0.001 TBDPEN_T5_RESIDUAL_EPOCHS=5
      TBDPEN_T5_ETA_BOUNDARY=0.5 TBDPEN_T5_N_CONFIDENT=50 TBDPEN_T5_N_BOUNDARY=100
      TBDPEN_T5_DIRECTED_RECLAIM=1 TBDPEN_T5_DR_CONTROL=gated
      TBDPEN_T5_DR_MODE=full TBDPEN_T5_DR_ETA=0.5 TBDPEN_T5_DR_TAU_G=0.0
      TBDPEN_T5_DR_KAPPA_FLOOR=0.0 TBDPEN_T5_DETERMINISTIC_ROUTE=1
      TBDPEN_T5_ROUTER_SEED="${seed}")
    if [[ "${phase}" == train || "${phase}" == all ]]; then
      "${T5_FULL_ENV[@]}" PHASE=train bash "${SCRIPT_DIR}/run_t5_sepia_cl.sh" \
        --order "${order}" --data_dir "${CL_DATA}" --config "${T5_CFG}" \
        --model "${M_T5L}" --run_name "${run}"
    fi
    if [[ "${phase}" == eval || "${phase}" == all ]]; then
      "${T5_FULL_ENV[@]}" PHASE=eval bash "${SCRIPT_DIR}/run_t5_sepia_cl.sh" \
        --order "${order}" --data_dir "${CL_DATA}" --config "${T5_CFG}" \
        --model "${M_T5L}" --run_name "${run}"
    fi
    ;;
  trace)
    order="${2:-}"; seed="${3:-}"; phase="${4:-}"
    [[ -n "${order}" && -n "${seed}" && ( "${phase}" == train || "${phase}" == eval ) ]] || { printf 'Usage: !bash scripts/run_priority_experiments.sh trace ORDER SEED {train|eval}\n' >&2; exit 2; }
    run="sigroute_trace_${order}_dr_strict_anyssr_s${seed}"
    EMBEDDING_DIR="${TRACE_EMBEDDINGS}" PHASE="${phase}" SMART_RESUME=1 TBDPEN_EXPERT_OPT=1 TBDPEN_DR=1 SIGROUTE_STRICT_CAUSAL=1 \
      bash "${SCRIPT_DIR}/run_sepia_trace_llama_cl.sh" --order "${order}" --data_dir "${TRACE_DATA}" --config "${TRACE_CFG}" --model "${M_L27B}" --num_gpus 1 --seed "${seed}" --run_name "${run}"
    ;;
  trace-dr-off)
    order="${2:-}"; seed="${3:-}"; phase="${4:-}"
    [[ -n "${order}" && -n "${seed}" && ( "${phase}" == train || "${phase}" == eval ) ]] || { printf 'Usage: !bash scripts/run_priority_experiments.sh trace-dr-off ORDER SEED {train|eval}\n' >&2; exit 2; }
    run="sigroute_trace_${order}_base_strict_anyssr_s${seed}"
    EMBEDDING_DIR="${TRACE_EMBEDDINGS}" PHASE="${phase}" SMART_RESUME=1 TBDPEN_EXPERT_OPT=1 TBDPEN_DR=0 SIGROUTE_STRICT_CAUSAL=1 \
      bash "${SCRIPT_DIR}/run_sepia_trace_llama_cl.sh" --order "${order}" --data_dir "${TRACE_DATA}" --config "${TRACE_CFG}" --model "${M_L27B}" --num_gpus 1 --seed "${seed}" --run_name "${run}"
    ;;
  oracle)
    order="${2:-}"; seed="${3:-}"
    [[ -n "${order}" && -n "${seed}" ]] || { printf 'Usage: !bash scripts/run_priority_experiments.sh oracle ORDER SEED\n' >&2; exit 2; }
    EMBEDDING_DIR="${TRACE_EMBEDDINGS}" PHASE=eval SMART_RESUME=1 TBDPEN_EXPERT_OPT=1 TBDPEN_DR=1 SIGROUTE_STRICT_CAUSAL=1 \
      bash "${SCRIPT_DIR}/run_sepia_trace_llama_cl.sh" --order "${order}" --data_dir "${TRACE_DATA}" --config "${TRACE_CFG}" --model "${M_L27B}" --num_gpus 1 --seed "${seed}" --oracle_current_task_only --run_name "sigroute_trace_${order}_dr_strict_anyssr_s${seed}"
    ;;
  diagnostics)
    # Refactor leftover: run root moved to <root>/outputs/logs_and_outputs and
    # the T5 embedding cache to <root>/data/embeddings_t5.
    TRACE_O1_TASKS="C-STANCE,FOMC,MeetingBank,Py150,ScienceQA,NumGLUE-cm,NumGLUE-ds,20Minuten"
    TRACE_O2_TASKS="NumGLUE-cm,NumGLUE-ds,FOMC,20Minuten,C-STANCE,Py150,MeetingBank,ScienceQA"
    python "${REPO_ROOT}/analysis/routing_report.py" --router_dir "${REPO_ROOT}/outputs/logs_and_outputs/sigroute_trace_order1_dr_strict_anyssr_s42/outputs/8-20Minuten/saved_weights/sepia_router" --emb_dir "${TRACE_EMBEDDINGS}" --tasks "${TRACE_O1_TASKS}" --split test --out "routing_trace_o1_dr_s42.json"
    python "${REPO_ROOT}/analysis/routing_report.py" --router_dir "${REPO_ROOT}/outputs/logs_and_outputs/sigroute_trace_order2_dr_strict_anyssr_s42/outputs/8-ScienceQA/saved_weights/sepia_router" --emb_dir "${TRACE_EMBEDDINGS}" --tasks "${TRACE_O2_TASKS}" --split test --out "routing_trace_o2_dr_s42.json"
    python "${REPO_ROOT}/analysis/routing_report.py" --router_dir "${REPO_ROOT}/outputs/logs_and_outputs/sigroute_t5l_long_order3_gainlora_s42/outputs/15-wic/saved_weights" --emb_dir "${REPO_ROOT}/data/embeddings_t5/t5-large/Long_Sequence" --tasks "yelp,amazon,mnli,cb,copa,qqp,rte,imdb,sst2,dbpedia,agnews,yahoo,multirc,boolq,wic" --split test --out "routing_t5l_long_o3_s42.json"
    ;;
  router-ablation)
    TASKS="C-STANCE,FOMC,MeetingBank,Py150,ScienceQA,NumGLUE-cm,NumGLUE-ds,20Minuten"
    COMMON=(python "${REPO_ROOT}/entrypoints/run_continual_routing.py" --embedding_dir "${TRACE_EMBEDDINGS}" --task_order "${TASKS}" --eval_split test --eval_every_tasks 1 --router_type tbdpen --no_til_degradation --topology_k 6 --energy_hidden 256 --residual_lr 5e-5 --residual_epochs 12 --eta_boundary 0.3 --n_confident 1000 --seed 42)
    "${COMMON[@]}" --srt_K_components 1 --srt_shrinkage none --score_dist gaussian --router_mode score --n_boundary 0 --output_dir routing_ablation/g0_gauss_k1_s42
    "${COMMON[@]}" --srt_K_components 4 --srt_shrinkage none --score_dist gaussian --router_mode score --n_boundary 0 --output_dir routing_ablation/g1_mixture_s42
    "${COMMON[@]}" --srt_K_components 4 --srt_shrinkage ss_diag --score_dist gaussian --router_mode score --n_boundary 0 --output_dir routing_ablation/g2_shrink_s42
    "${COMMON[@]}" --srt_K_components 4 --srt_shrinkage ss_diag --score_dist student_t --router_mode score --n_boundary 0 --output_dir routing_ablation/g3_student_s42
    "${COMMON[@]}" --srt_K_components 4 --srt_shrinkage ss_diag --score_dist student_t --router_mode residual --n_boundary 0 --output_dir routing_ablation/g4_residual_s42
    "${COMMON[@]}" --srt_K_components 4 --srt_shrinkage ss_diag --score_dist student_t --router_mode full --n_boundary 0 --output_dir routing_ablation/g5_graph_s42
    "${COMMON[@]}" --srt_K_components 4 --srt_shrinkage ss_diag --score_dist student_t --router_mode full --n_boundary 1200 --output_dir routing_ablation/g6_witness_s42
    ;;
  *)
    printf 'Usage: !bash scripts/run_priority_experiments.sh t5 ORDER SEED [train|eval|all]\n       !bash scripts/run_priority_experiments.sh {trace|trace-dr-off} ORDER SEED {train|eval}\n       !bash scripts/run_priority_experiments.sh oracle ORDER SEED\n       !bash scripts/run_priority_experiments.sh {diagnostics|router-ablation}\n' >&2
    exit 2
    ;;
esac
