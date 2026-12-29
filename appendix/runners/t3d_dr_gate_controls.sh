#!/usr/bin/env bash
# =============================================================================
# Appendix item T3-d -- the directed-regulariser gate controls: does the
# competition gate c matter, does the target-support gate kappa matter, and is
# picking the teacher u* by score better than picking an old expert at random?
#
# ############################################################################
# # COST: RETRAIN TIER. one control = one complete expert bank = 15          #
# #   sequential LoRA expert trainings (Long Sequence: 10 epochs each) +     #
# #   one 15-round continual eval. The default control list has FOUR         #
# #   entries = 4 expert-bank trainings = 60 expert trainings + 60 eval      #
# #   rounds. This is the most expensive item in the T3 tier.                #
# #   `gated` REPRODUCES the published Full configuration; if that run is    #
# #   on the machine, drop it --                                             #
# #     --controls c_only,kappa_only,random_teacher                          #
# #   -- and compare against the published row instead. That saves a bank.   #
# ############################################################################
#
# NO CODE CHANGE IS REQUIRED FOR ANY OF THIS
#   Every control below is already implemented and wired in the trainer; the
#   only thing missing is GPU time. That is what makes this item unusual: it
#   answers the three sharpest DR questions in the four reviews AT ONCE, and the
#   engineering cost is zero.
#     src/sigroute/trainer/seq2seq.py:213-221   accepted values, validated with
#                                               a raise on anything else
#     src/sigroute/trainer/seq2seq.py:578-580   use_c / use_kappa wiring
#     src/sigroute/trainer/seq2seq.py:546-549   random_teacher path
#     src/sigroute/trainer/seq2seq.py:598-...   ungated_kd path
#
# WHAT EACH CONTROL MEANS -- READ THIS BEFORE LABELLING THE APPENDIX TABLE
#   The names are easy to mis-report. In the trainer the wiring is
#       use_c     = (control != "kappa_only")
#       use_kappa = (control != "c_only")
#   so:
#     gated          both gates. This IS the published method (Full row).
#     c_only         keep the competition gate c, DROP the target-support gate
#                    kappa. Answers: does kappa matter?
#     kappa_only     keep kappa, DROP c. Answers: does the competition gate
#                    matter?
#     random_teacher both gates kept, but u* is drawn uniformly at random from
#                    the admissible old experts instead of taken as the argmax
#                    of the score. Answers: is score-based teacher selection
#                    better than any old expert?
#     ungated_kd     uniform KD from the top-scoring old expert with the gates
#                    removed and the auxiliary-loss strength mean-matched to the
#                    gated run. Answers the "is DR just KD?" objection. Requires
#                    DR_MODE=full and DETERMINISTIC_ROUTE=1, both of which the
#                    matched environment already sets. OPTIONAL -- one more bank.
#     ungated_kd_fixed_eta  same, without the mean-matching scalar.
#
# REVIEWER POINTS ANSWERED
#   * #1 question 3, second half: "what happens when kappa is moderate (0.3-0.5),
#     indicating partial agreement? Does the regularization still help, or does
#     it introduce noise?" -- c_only removes kappa entirely and is the strongest
#     version of that question.
#   * #1 weakness: "The competition-aware training objective assumes frozen
#     teachers are beneficial in overlapping regions ... The paper does not
#     analyze failure modes where this regularization hurts performance."
#   * #2 question 3 and #3 (multi-teacher / teacher-choice concerns):
#     random_teacher is the cheap bound on how much the CHOICE of u* is worth,
#     and it is the evidence the plan uses to argue that a multi-teacher
#     extension (T3-e) is not worth running.
#   * #3, #4 hyperparameter/robustness weaknesses: the gate structure is the
#     part of the objective with no ablation at all today.
#
# RUN THESE CHEAPER ITEMS FIRST -- THEY PREDICT WHICH CONTROL IS INTERESTING
#   1. analysis/dr_gate_dist.py (item C2, GPU-light) dumps the empirical
#      distributions of c, kappa and c*kappa. If c is close to 1 on nearly every
#      gated sample, dropping it (kappa_only) cannot change much and that bank
#      is predictable; the same argument runs the other way for kappa.
#   2. analysis/directional_risk.py --dr_tau_g 0.8 --routing_only (0-GPU) prints
#      the admissible set A_t per round. If |A_t| is 0 or 1 on most rounds, then
#      "random among admissible" IS the argmax and random_teacher is vacuous --
#      do not spend that bank, report the |A_t| distribution instead.
#   Both cost minutes. Four banks do not.
#
# SEEDS AND THE RANDOM CONTROL
#   random_teacher draws from a generator seeded by TBDPEN_T5_DR_RANDOM_TEACHER_SEED,
#   which defaults to the router seed, i.e. --seed (seq2seq.py:231-239). One run
#   is therefore ONE DRAW of a stochastic control; a single number from it is not
#   a distribution and the appendix must say n=1 (or pay for more draws).
#   If you do want a second draw, give it a different --run-prefix: the driver's
#   seed marker keys on --seed only, so a second draw under the same run name
#   would be silently smart-skipped into the first draw's artifacts.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (preflight, before any GPU)
#   1. a CUDA GPU (nvidia-smi); --allow-no-gpu overrides, --dry-run bypasses
#   2. <data-dir>/<benchmark>/<task>/train.json for all tasks of --order
#   3. <t5-configs>/gen_script_<bench>_<tag>_t5_configs/<task>/  for all tasks
#   4. <emb-root>/<model_short>/<benchmark>/<task>/train.npz for all tasks --
#      missing is not fatal but triggers the driver's GPU extract phase
#   5. one repo-root compat symlink -- see the LAYOUT COMPATIBILITY block in
#      appendix/runners/_t5_retrain_common.sh
#
# WHAT IS HELD FIXED
#   The published protocol from scripts/run_priority_experiments.sh:47-68,
#   copied into _t5_retrain_common.sh:t3_build_matched_env, including
#   DR_ETA=0.5, DR_TAU_G=0.8, DR_MODE=full, DR_KAPPA_FLOOR=0.0 and
#   DETERMINISTIC_ROUTE=1. Only TBDPEN_T5_DR_CONTROL moves.
#
# WRITES
#   <out-dir>/t3d_<order>_s<seed>.json        machine-readable AP/FT per control
#   <out-dir>/<run_name>_<phase>.log          full driver logs
#   outputs/logs_and_outputs/<run_name>/      the expert banks themselves
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT

ITEM="t3d"
PROTOCOL="t3d_dr_gate_controls_v1"
SWEEP_VAR="TBDPEN_T5_DR_CONTROL"
SWEEP_TAG="dr_"

# Mirrors the accepted set validated in src/sigroute/trainer/seq2seq.py:213-221.
T3D_ACCEPTED="gated ungated_kd ungated_kd_fixed_eta c_only kappa_only random_teacher"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${CONTROLS:=gated,c_only,kappa_only,random_teacher}"
: "${SEED:=42}"
: "${MODEL:=google-t5/t5-large}"
: "${DATA_DIR:=${REPO_ROOT}/data/CL_Benchmark}"
: "${CONFIG:=${REPO_ROOT}/configs/t5_sepia_defaults.env}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/t3d}"
: "${EMB_ROOT:=${REPO_ROOT}/data/embeddings_t5}"
: "${T5_CONFIG_ROOT:=${REPO_ROOT}/data/t5_configs}"
: "${RUN_PREFIX:=sigroute_t5l}"
: "${GPU_IDS:=0}"
: "${PHASE:=all}"
: "${DRY_RUN:=0}"
: "${COMPAT_LINKS:=1}"
: "${ALLOW_NO_GPU:=0}"

usage() {
    awk 'NR == 1 { next } /^#/ { print; next } { exit }' "$0"
    cat <<USAGE

Usage: bash appendix/runners/t3d_dr_gate_controls.sh [options]

  --order ORDER        long_order3 | long_order4 | superni_order1 | superni_order2
                       (default: ${ORDER})
  --controls LIST      comma-separated, from
                       {${T3D_ACCEPTED}}
                       (default: ${CONTROLS})
                       one control = one expert bank = GPU; \`gated\` is the
                       published Full configuration
  --seed INT           run seed; also the router seed and the random-teacher
                       seed (default: ${SEED})
  --model PATH         T5 model id or local path (default: ${MODEL})
  --data-dir DIR       CL_Benchmark root (default: ${DATA_DIR})
  --config PATH        defaults .env sourced by the driver (default: ${CONFIG})
  --out-dir DIR        logs + JSON report (default: ${OUT_DIR})

  additive options (none of them change what is measured):
  --phase PHASE        train | eval | all (default: ${PHASE})
  --gpu-ids IDS        CUDA_VISIBLE_DEVICES for the driver (default: ${GPU_IDS})
  --emb-root DIR       embedding ROOT holding <model_short>/<benchmark>/...
                       (default: ${EMB_ROOT})
  --t5-configs DIR     task-config root (default: ${T5_CONFIG_ROOT})
  --run-prefix STR     run-name prefix (default: ${RUN_PREFIX}); use a distinct
                       prefix for a second random_teacher draw
  --python BIN         interpreter for the helper snippets (default: ${PYTHON_BIN})
  --no-compat-links    refuse to create the repo-root compat symlink
  --allow-no-gpu       proceed without nvidia-smi (this will crawl)
  --dry-run            print the plan and the driver commands; trains nothing
  -h, --help           this text
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDER="$2"; shift 2 ;;
        --controls) CONTROLS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --phase) PHASE="$2"; shift 2 ;;
        --gpu-ids) GPU_IDS="$2"; shift 2 ;;
        --emb-root) EMB_ROOT="$2"; shift 2 ;;
        --t5-configs) T5_CONFIG_ROOT="$2"; shift 2 ;;
        --run-prefix) RUN_PREFIX="$2"; shift 2 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --no-compat-links) COMPAT_LINKS=0; shift ;;
        --allow-no-gpu) ALLOW_NO_GPU=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

# shellcheck source=appendix/runners/_t5_retrain_common.sh
. "${SCRIPT_DIR}/_t5_retrain_common.sh"

TRAINER_SRC="${REPO_ROOT}/src/sigroute/trainer/seq2seq.py"
[[ -f "${TRAINER_SRC}" ]] || t3_die "missing trainer: ${TRAINER_SRC}"

t3_split_values "${CONTROLS}" "--controls"
for value in "${T3_VALUES[@]}"; do
    case " ${T3D_ACCEPTED} " in
        *" ${value} "*) ;;
        *) t3_die "--controls got '${value}', which the trainer rejects." \
                  "accepted: ${T3D_ACCEPTED}" \
                  "(src/sigroute/trainer/seq2seq.py:213-221)" ;;
    esac
    # Catch an upstream rename before a bank is spent, not after.
    grep -q "\"${value}\"" "${TRAINER_SRC}" \
        || t3_die "control '${value}' does not appear in ${TRAINER_SRC}." \
                  "The accepted set in this runner is stale; re-read seq2seq.py:213-221."
done

# sklearn k-means sits under the signature partition. Pinned to 1 thread for
# reduction-order determinism; the README says this is not optional on macOS.
: "${OMP_NUM_THREADS:=1}"
export OMP_NUM_THREADS
export KMP_DUPLICATE_LIB_OK=TRUE

t3_preflight
t3_build_matched_env
t3_print_plan

printf '[%s] LABELLING WARNING for the appendix table:\n' "${ITEM}"
printf '[%s]   c_only     = competition gate KEPT, target-support gate kappa DROPPED\n' "${ITEM}"
printf '[%s]   kappa_only = kappa KEPT, competition gate c DROPPED\n' "${ITEM}"
printf '[%s]   (use_c = control != kappa_only ; use_kappa = control != c_only)\n' "${ITEM}"
printf '[%s] Reference (published, gated, Long Sequence):\n' "${ITEM}"
printf '[%s]   O4 AP 81.47 FT 0.05 | O3 AP 82.05 FT 0.04\n' "${ITEM}"
printf '[%s]   no-DR rung "+ Geometry weighting": O4 AP 80.78 FT 0.27 | O3 AP 81.35 FT 0.22\n' "${ITEM}"

for value in "${T3_VALUES[@]}"; do
    t3_run_variant "${value}"
done

t3_collect_report

printf '\n[%s] Every control is a SINGLE run at seed %s. random_teacher in particular is\n' "${ITEM}" "${SEED}"
printf '[%s] one draw of a stochastic procedure: report it as n=1 or pay for more draws\n' "${ITEM}"
printf '[%s] with a distinct --run-prefix. Do not read a sub-0.2 AP difference between\n' "${ITEM}"
printf '[%s] two controls as a result without the bootstrap CI from analysis/bootstrap_ci.py.\n' "${ITEM}"
