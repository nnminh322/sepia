#!/usr/bin/env bash
# =============================================================================
# GPU pipeline — "chứng minh DR có tác dụng" + các phân tích còn thiếu.
#
# Chạy trên máy CÓ GPU. Ba thứ cần có sẵn trên máy đó:
#   1. repo sepia (script này nằm ở gốc repo)
#   2. data/CL_Benchmark/Long_Sequence  (data)
#   3. run DR-ON order3 đã train (saved_weights 15 round) — chính là output Kaggle
#      `sigroute_t5l_long_order3_s42`. Trỏ RUN_DIR vào nó.
#
# Chạy từng STEP một (không chạy cả file một lần) để kiểm tra output mỗi bước.
# =============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONUNBUFFERED=1

# ── CONFIG (sửa cho khớp máy GPU) ───────────────────────────────────────────
# ORDER chọn Long order3 hoặc order4; mọi tham số phụ thuộc order suy ra từ đây.
ORDER="${ORDER:-order3}"
case "$ORDER" in
  order3)
    TASKS_DEF="yelp,amazon,mnli,cb,copa,qqp,rte,imdb,sst2,dbpedia,agnews,yahoo,multirc,boolq,wic"
    LAST="wic"; ORDNAME="long_order3"
    RUN_DEF="$PWD/outputs/logs_and_outputs/sigroute_t5l_long_order3_s42" ;;
  order4)
    TASKS_DEF="mnli,cb,wic,copa,qqp,boolq,rte,imdb,yelp,amazon,sst2,dbpedia,agnews,multirc,yahoo"
    LAST="yahoo"; ORDNAME="long_order4"
    RUN_DEF="$PWD/outputs/logs_and_outputs/sigroute_t5l_long_order4_s42" ;;
  *) echo "!! ORDER phải là order3 hoặc order4 (đang: $ORDER)"; exit 1 ;;
esac

MODEL="${MODEL:-google-t5/t5-large}"          # hoặc /kaggle/input/.../t5-large
# Refactor leftover: inputs moved under <root>/data/ (CL_Benchmark,
# embeddings_t5, t5_configs) and run/analysis outputs under <root>/outputs/.
DATA_DIR="${DATA_DIR:-$PWD/data/CL_Benchmark}"
EMB_DIR="${EMB_DIR:-$PWD/data/embeddings_t5/t5-large/Long_Sequence}"
RUN_DIR="${RUN_DIR:-$RUN_DEF}"
DEVICE="${DEVICE:-cuda}"
TASKS="${TASKS:-$TASKS_DEF}"
CFG_DIR="$PWD/data/t5_configs/gen_script_${ORDNAME}_t5_configs/${LAST}"   # round cuối (test list cộng dồn)
OUT_ON="$PWD/outputs/routing_dr/${ORDER}_dron"
OUT_OFF="$PWD/outputs/routing_dr/${ORDER}_droff"
OUT_PROXY="$PWD/outputs/routing_dr/${ORDER}_proxy"
OUT_KD="$PWD/outputs/routing_dr/${ORDER}_ungated_kd"
PAIR_OFF="$PWD/outputs/routing_dr/${ORDER}_full_vs_droff.json"
PAIR_KD="$PWD/outputs/routing_dr/${ORDER}_full_vs_ungated_kd.json"

# Shared Full/Off/KD protocol. Only DIRECTED_RECLAIM and DR_CONTROL differ.
# Values equal the ordinary T5 config defaults; spelling them out prevents an
# inherited environment from creating an unmatched control.
T5_MATCHED_ENV=(env
  SEED=42 BSZ=16 GA=2 EVAL_EVERY=1 BF16=0 GRAD_CKPT=0
  TBDPEN_T5_K=5 TBDPEN_T5_TOPOLOGY_K=8 TBDPEN_T5_TIL_DEGRADATION=0
  TBDPEN_T5_SHRINKAGE=ss_diag TBDPEN_T5_SCORE=student_t TBDPEN_T5_ROUTER_MODE=full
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
  TBDPEN_T5_DR_MODE=full TBDPEN_T5_DR_ETA=0.5
  TBDPEN_T5_DR_TAU_G="${DR_TAU_G:-0.8}" TBDPEN_T5_DR_KAPPA_FLOOR=0.0
  TBDPEN_T5_DETERMINISTIC_ROUTE=1 TBDPEN_T5_ROUTER_SEED=42)

invalidate_t5_eval_state() {
  local run_dir="$1"
  local outputs="$run_dir/outputs"
  [[ -d "$outputs" ]] || return 0
  # Each task cache contains predictions from every available expert. Replacing
  # even one expert therefore invalidates the complete cache and every eval row.
  rm -rf "$outputs/pred_cache"
  find "$outputs" -type f \( \
    -name .eval_done -o \
    -name evaluation_sources.json -o \
    -name predict_predictions.jsonl -o \
    -name all_results.json -o \
    -name eval.log \
  \) -delete
  rm -f "$outputs/task_order.txt"
}

complete_dr_run() {
  local run_dir="$1" idx=1 task saved
  [[ -d "$run_dir/outputs" ]] || return 1
  [[ -f "$run_dir/outputs/15-$LAST/saved_weights/tbdpen_stats.npz" ]] || return 1
  IFS=',' read -r -a _dr_tasks <<< "$TASKS"
  for task in "${_dr_tasks[@]}"; do
    saved="$run_dir/outputs/$idx-$task/saved_weights"
    [[ -f "$saved/lora_weights_A.pt" && -f "$saved/lora_weights_B.pt" ]] || return 1
    idx=$((idx + 1))
  done
}

resolve_complete_dr_run() {
  local requested="$RUN_DIR" root stats candidate
  local -a complete_candidates=()
  if complete_dr_run "$requested"; then
    return 0
  fi

  echo "[DR-PREFLIGHT] requested RUN_DIR is absent or incomplete: $requested" >&2
  # Kaggle outputs are often restored under a dataset/output subdirectory
  # rather than the current repo's logs_and_outputs. Find a complete run and
  # use it automatically only when the choice is unambiguous.
  for root in "$PWD/outputs/logs_and_outputs" "$PWD/output" /kaggle/working /kaggle/input; do
    [[ -d "$root" ]] || continue
    while IFS= read -r stats; do
      candidate="${stats%/outputs/15-$LAST/saved_weights/tbdpen_stats.npz}"
      if complete_dr_run "$candidate"; then
        case " ${complete_candidates[*]-} " in
          *" $candidate "*) ;;
          *) complete_candidates+=("$candidate") ;;
        esac
      fi
    done < <(find "$root" -type f \
      -path "*/outputs/15-$LAST/saved_weights/tbdpen_stats.npz" -print 2>/dev/null)
  done

  if [[ ${#complete_candidates[@]} -eq 1 ]]; then
    RUN_DIR="${complete_candidates[0]}"
    echo "[DR-PREFLIGHT] auto-selected complete RUN_DIR=$RUN_DIR"
    return 0
  fi
  if [[ ${#complete_candidates[@]} -gt 1 ]]; then
    echo "[DR-PREFLIGHT] multiple complete runs found; set RUN_DIR to exactly one:" >&2
    printf '  %s\n' "${complete_candidates[@]}" >&2
  else
    echo "[DR-PREFLIGHT] no complete DR-ON run found." >&2
    echo "[DR-PREFLIGHT] Need all 15 lora_weights_A.pt/B.pt files plus the final tbdpen_stats.npz." >&2
  fi
  exit 2
}

STEP="${1:-help}"
# Extraction and standalone router controls do not consume a trained Full run.
# Every DR analysis/control does, so fail before spending GPU time if it is
# missing instead of merely warning and producing no result.
case "$STEP" in
  dr-on|splice-off|retrain-off|dr-off|dr-proxy|kd-control)
    resolve_complete_dr_run ;;
esac

echo "ORDER=$ORDER  MODEL=$MODEL  DEVICE=$DEVICE"
echo "RUN_DIR=$RUN_DIR"
case "$STEP" in

# ── STEP 0: extract test embeddings cho Long (GPU, ~vài phút) ────────────────
# Bắt buộc: run Kaggle chỉ có train.npz, phần route-trên-test cần test.npz.
extract)
  python src/sigroute/embeddings/extract_t5.py \
    --model "$MODEL" --data_root "$DATA_DIR" --output_dir "$PWD/data/embeddings_t5" \
    --benchmarks Long_Sequence --max_length 512 --batch_size 64 \
    --device "$DEVICE" --splits test
  ;;

# ── STEP 1: DR-ON C-matrix — CÂU TRẢ LỜI "DR có tác dụng" ────────────────────
# Route toàn bộ test bằng router O3 -> misroute event -> NLL(f_t) vs NLL(f_u).
# Có bước tự-kiểm-chứng routing vs prediction thật của run.
dr-on)
  echo ">>> DR-ON artifact=$OUT_ON/c_matrix.json; computed summary is printed last."
  python analysis/directional_risk.py \
    --run_dir "$RUN_DIR" --model "$MODEL" --data_dir "$DATA_DIR" \
    --task_config_dir "$CFG_DIR" --emb_dir "$EMB_DIR" --task_order "$TASKS" \
    --lora_r 8 --device "$DEVICE" --batch_size 32 \
    --dr_tau_g "${DR_TAU_G:-0.8}" \
    --out "$OUT_ON"
  ;;

# ── STEP 2: splice DR-OFF (train lẻ CHỈ các expert bị gate — exact, xem note) ─
# Nhánh OFF không có teacher => mỗi expert độc lập; expert không bị gate ON==OFF.
# Danh sách task bị gate (từ log train O3): amazon cb qqp rte imdb dbpedia agnews yahoo multirc boolq
splice-off)
  OFF="${RUN_DIR}${DR_SPLICE_SUFFIX:-_droff}"
  # Tự suy danh sách round bị gate từ log DR-ON: "<idx+1>-<task>" cho mọi task có active>0.
  # (idx trong log là arrival 0-based; thư mục round là 1-based -> idx+1.)
  GATED_DIRS=$(grep -rh "old pairs active" "$RUN_DIR"/outputs/*/train.log 2>/dev/null \
    | sed -E 's/.*task=([^ ]+) \(idx ([0-9]+)\): ([0-9]+)\/.*/\3 \2 \1/' \
    | awk '$1>0 {print ($2+1)"-"$3}' | sort -u)
  [[ -z "$GATED_DIRS" ]] && { echo "!! Không parse được task bị gate từ log $RUN_DIR/outputs/*/train.log"; exit 1; }
  echo ">>> Round bị gate (DR bắn): $GATED_DIRS"
  if [[ -d "$OFF" ]]; then
    if [[ "${DR_SPLICE_FORCE:-0}" != "1" ]]; then
      echo "!! $OFF ĐÃ TỒN TẠI. Để RESUME: bỏ qua splice, chạy thẳng lệnh retrain (smart-skip tự tiếp tục)."
      echo "!! Muốn làm lại nhánh TỪ ĐẦU (xóa mọi expert đã train): DR_SPLICE_FORCE=1 bash scripts/run_gpu_dr_analysis.sh splice-off"
      exit 1
    fi
    rm -rf "$OFF"
  fi
  cp -r "$RUN_DIR" "$OFF"
  for rd in $GATED_DIRS; do
    rm -rf "$OFF/outputs/$rd/saved_weights"      # buộc retrain expert bị gate (DR tắt)
  done
  invalidate_t5_eval_state "$OFF"
  echo ">>> Đã xoá saved_weights bị gate và toàn bộ pred_cache/eval outputs trong $OFF."
  echo ">>> Giờ chạy: bash scripts/run_gpu_dr_analysis.sh retrain-off"
  ;;

# ── STEP 2b: retrain/eval nhánh OFF bằng đúng protocol Full/KD ───────────────
retrain-off)
  OFF="${RUN_DIR}${DR_SPLICE_SUFFIX:-_droff}"
  [[ -d "$OFF/outputs" ]] || { echo "!! Chưa có nhánh OFF; chạy splice-off trước"; exit 1; }
  OFF_RUN_NAME="$(basename "$OFF")"
  OFF_ENV=("${T5_MATCHED_ENV[@]}" TBDPEN_T5_DIRECTED_RECLAIM=0 TBDPEN_T5_DR_CONTROL=gated)
  "${OFF_ENV[@]}" PHASE=train bash scripts/run_t5_sepia_cl.sh \
    --order "$ORDNAME" --data_dir "$DATA_DIR" \
    --config configs/t5_sepia_defaults.env --model "$MODEL" --run_name "$OFF_RUN_NAME"
  "${OFF_ENV[@]}" PHASE=eval bash scripts/run_t5_sepia_cl.sh \
    --order "$ORDNAME" --data_dir "$DATA_DIR" \
    --config configs/t5_sepia_defaults.env --model "$MODEL" --run_name "$OFF_RUN_NAME"
  ;;

# ── STEP 3: DR-OFF C-matrix trên CÙNG event list -> cặp on/off ───────────────
dr-off)
  OFF="${RUN_DIR}${DR_SPLICE_SUFFIX:-_droff}"
  OFF_RUN_NAME="$(basename "$OFF")"
  python analysis/directional_risk.py \
    --run_dir "$OFF" --model "$MODEL" --data_dir "$DATA_DIR" \
    --task_config_dir "$CFG_DIR" --emb_dir "$EMB_DIR" --task_order "$TASKS" \
    --lora_r 8 --device "$DEVICE" --batch_size 32 \
    --events-from "$OUT_ON/events.json" --require-routing-invariance \
    --dr_tau_g "${DR_TAU_G:-0.8}" \
    --out "$OUT_OFF"
  echo ">>> DR-Off continual AP/FT/Fwt/BWT"
  python src/sigroute/evaluation/metrics_cl.py "$OFF_RUN_NAME" "$OFF_RUN_NAME" --metric exact_match
  echo ">>> Paired Full−Off artifact: $PAIR_OFF"
  python entrypoints/pinned_rescore.py \
    --reference-events "$OUT_ON/events.json" --control-events "$OUT_OFF/events.json" \
    --reference-label Full --control-label DR-Off --out "$PAIR_OFF"
  ;;

# ── STEP 3b: kiểm tra proxy geometry (không load T5 / không train) ─────────────
dr-proxy)
  echo ">>> Proxy artifact=$OUT_PROXY/proxy_distance.json; computed summary is printed last."
  python analysis/directional_risk.py \
    --run_dir "$RUN_DIR" --model "$MODEL" --data_dir "$DATA_DIR" \
    --task_config_dir "$CFG_DIR" --emb_dir "$EMB_DIR" --task_order "$TASKS" \
    --device "$DEVICE" --events-from "$OUT_ON/events.json" \
    --require-routing-invariance --dr_tau_g "${DR_TAU_G:-0.8}" \
    --proxy_distance --routing_only --out "$OUT_PROXY"
  ;;

# ── STEP 3c: matched ungated-KD control; run riêng, không splice/xóa run cũ ──
kd-control)
  KD_RUN_NAME="${KD_RUN_NAME:-sigroute_t5l_${ORDNAME}_s42_ungated_kd}"
  KD_EXPECTED_RUN_DIR="$PWD/outputs/logs_and_outputs/$KD_RUN_NAME"
  KD_RUN_DIR="${KD_RUN_DIR:-$KD_EXPECTED_RUN_DIR}"
  [[ "$KD_RUN_DIR" == "$KD_EXPECTED_RUN_DIR" ]] || {
    echo "!! KD_RUN_DIR phải trùng output của run_name: $KD_EXPECTED_RUN_DIR"; exit 1;
  }
  KD_LABEL="expert_ungated_kd"
  # Pin the complete method environment so inherited shell state cannot alter
  # this matched control. The label makes train smart-resume validate both the
  # checkpoint content and this exact environment before skipping a round.
  KD_ENV=("${T5_MATCHED_ENV[@]}" TBDPEN_T5_DIRECTED_RECLAIM=1 TBDPEN_T5_DR_CONTROL=ungated_kd)
  "${KD_ENV[@]}" PHASE=train bash scripts/run_t5_sepia_cl.sh \
    --order "$ORDNAME" --data_dir "$DATA_DIR" \
    --config configs/t5_sepia_defaults.env --model "$MODEL" \
    --run_name "$KD_RUN_NAME" --ablation_name "$KD_LABEL"

  # This standalone label is intentionally outside the crossed-suite registry.
  # Eval is therefore fail-fresh: discard every legacy marker/cache, then record
  # a new labeled manifest instead of trusting unsafe ordinary smart-skip state.
  invalidate_t5_eval_state "$KD_RUN_DIR"
  "${KD_ENV[@]}" PHASE=eval bash scripts/run_t5_sepia_cl.sh \
    --order "$ORDNAME" --data_dir "$DATA_DIR" \
    --config configs/t5_sepia_defaults.env --model "$MODEL" \
    --run_name "$KD_RUN_NAME" --ablation_name "$KD_LABEL"
  python analysis/directional_risk.py \
    --run_dir "$KD_RUN_DIR" --model "$MODEL" --data_dir "$DATA_DIR" \
    --task_config_dir "$CFG_DIR" --emb_dir "$EMB_DIR" --task_order "$TASKS" \
    --lora_r 8 --device "$DEVICE" --batch_size 32 \
    --events-from "$OUT_ON/events.json" --require-routing-invariance \
    --dr_tau_g "${DR_TAU_G:-0.8}" --out "$OUT_KD"
  echo ">>> Ungated-KD continual AP/FT/Fwt/BWT"
  python src/sigroute/evaluation/metrics_cl.py "$KD_RUN_NAME" "$KD_RUN_NAME" --metric exact_match
  echo ">>> Paired Full−KD artifact: $PAIR_KD"
  python entrypoints/pinned_rescore.py \
    --reference-events "$OUT_ON/events.json" --control-events "$OUT_KD/events.json" \
    --reference-label Full --control-label Ungated-KD --out "$PAIR_KD"
  ;;

# ── STEP 4: router-lab lồng nhau trên Long (thang routing-acc) — CPU-được ────
# 7 bậc g0->g6 + 2 capacity controls; delta là bằng chứng cho từng thành phần router.
router-lab)
  COMMON=(--embedding_dir "$EMB_DIR" --task_order "$TASKS" --eval_split test
    --eval_every_tasks 1 --router_type tbdpen --no_til_degradation --topology_k 8
    --energy_hidden 128 --residual_lr 1e-3 --residual_epochs 5 --eta_boundary 0.5
    --n_confident 50 --seed 42 --srt_max_emb_samples 0 --strict_sample_cap
    --residual_max_samples 500 --deterministic_inference)
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 1 --srt_shrinkage none  --score_dist gaussian   --router_mode score    --n_boundary 0   --output_dir routing_ablation_long/g0_gauss_k1_s42
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 5 --srt_shrinkage none  --score_dist gaussian   --router_mode score    --n_boundary 0   --output_dir routing_ablation_long/g1_mixture_s42
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 5 --srt_shrinkage ss_diag --score_dist gaussian   --router_mode score    --n_boundary 0   --output_dir routing_ablation_long/g2_shrink_s42
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 5 --srt_shrinkage ss_diag --score_dist student_t  --router_mode score    --n_boundary 0   --output_dir routing_ablation_long/g3_student_s42
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 1 --srt_shrinkage ss_diag --score_dist student_t  --router_mode score    --n_boundary 0   --output_dir routing_ablation_long/control_stat_k1_s42
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 5 --srt_shrinkage ss_diag --score_dist student_t  --router_mode score    --n_boundary 0   --partition_mode random_balanced --partition_seed 42 --output_dir routing_ablation_long/control_random_k5_s42
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 5 --srt_shrinkage ss_diag --score_dist student_t  --router_mode residual --n_boundary 0   --output_dir routing_ablation_long/g4_residual_s42
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 5 --srt_shrinkage ss_diag --score_dist student_t  --router_mode full     --n_boundary 0   --output_dir routing_ablation_long/g5_graph_s42
  python entrypoints/run_continual_routing.py "${COMMON[@]}" --srt_K_components 5 --srt_shrinkage ss_diag --score_dist student_t  --router_mode full     --n_boundary 100 --output_dir routing_ablation_long/g6_witness_s42
  ;;

# ── STEP 5: aux-loss ablation TOÀN CỤC (AP/FT) — 1 train run T5-L Long ───────
abl-aux)
  PHASE=train SEED=42 BSZ=16 GA=2 TBDPEN_T5_GEO_LOSS=0 TBDPEN_T5_DIRECTED_RECLAIM=1 \
    bash scripts/run_t5_sepia_cl.sh --order long_order3 --data_dir "$DATA_DIR" \
    --config configs/t5_sepia_defaults.env --model "$MODEL" --run_name abl_nogeo_t5l_long_order3_s42
  PHASE=eval  SEED=42 BSZ=16 GA=2 TBDPEN_T5_GEO_LOSS=0 TBDPEN_T5_DIRECTED_RECLAIM=1 \
    bash scripts/run_t5_sepia_cl.sh --order long_order3 --data_dir "$DATA_DIR" \
    --config configs/t5_sepia_defaults.env --model "$MODEL" --run_name abl_nogeo_t5l_long_order3_s42
  ;;

# ── STEP 6: headline còn thiếu (nặng) — tham chiếu lệnh, chạy khi rảnh GPU ───
headline)
  cat <<'EOF'
Long O4 :  bash scripts/run_priority_experiments.sh t5 long_order4 42
SuperNI :  bash scripts/run_priority_experiments.sh t5 superni_order1 42
           bash scripts/run_priority_experiments.sh t5 superni_order2 42
T5-XL   :  SEED=42 BSZ=1 GA=32 TBDPEN_T5_DIRECTED_RECLAIM=1 bash scripts/run_t5_sepia_cl.sh \
             --order <order> --model <t5-3b path> --data_dir "$DATA_DIR" \
             --config configs/t5_sepia_defaults.env --run_name sigroute_t5xl_<order>_s42 --phase all
TRACE O2:  bash scripts/run_priority_experiments.sh trace order2 42 train
           bash scripts/run_priority_experiments.sh trace order2 42 eval
EOF
  ;;

*)
  cat <<'EOF'
Cách dùng:  bash scripts/run_gpu_dr_analysis.sh <step>

Thứ tự khuyến nghị (mục tiêu = chứng minh DR):
  extract     STEP 0  trích test.npz cho Long           [GPU, vài phút]
  dr-on       STEP 1  C-matrix DR-ON (câu trả lời chính) [GPU]
  splice-off  STEP 2  dựng nhánh DR-OFF (xoá 10 expert)  [CPU, rồi in lệnh retrain]
  retrain-off STEP 2b train/eval DR-OFF bằng protocol khóa [GPU]
  dr-off      STEP 3  C-matrix DR-OFF, cặp on/off        [GPU]
  dr-proxy    STEP 3b proxy-distance trên events đã ghim  [CPU/GPU router]
  kd-control  STEP 3c train/eval ungated-KD run riêng     [GPU]
  router-lab  STEP 4  g0..g6 + K1/random controls        [CPU-được]
  abl-aux     STEP 5  ablation aux-loss toàn cục         [GPU, 1 run]
  headline    STEP 6  in lệnh các run headline còn thiếu
EOF
  ;;
esac
