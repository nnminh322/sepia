#!/usr/bin/env bash
# =============================================================================
# Appendix item T3-c -- the direction of the token-level KL in the directed
# regulariser: mass-covering KL(f_u* || f_t) versus mode-seeking KL(f_t || f_u*).
#
# ############################################################################
# # COST: RETRAIN TIER. one direction = one complete expert bank = 15        #
# #   sequential LoRA expert trainings (Long Sequence: 10 epochs each) +     #
# #   one 15-round continual eval. The default --directions                  #
# #   teacher_student,student_teacher costs 2 banks. The teacher_student     #
# #   arm REPRODUCES the published configuration; if that run is already on  #
# #   the machine, `--directions student_teacher` spends ONE bank and the    #
# #   published Full row is the comparison. This is the lowest-priority      #
# #   retrain item in the plan -- spend it last.                             #
# ############################################################################
#
# REVIEWER POINT ANSWERED
#   #1, question 3, verbatim: "In Equation 11, the regularization direction is
#   D_KL(f_u* || f_t), pulling f_t toward f_u*. Could the authors comment on why
#   the reverse direction D_KL(f_t || f_u*) was not used, and whether the
#   asymmetric choice matters in practice?"
#
# THE ARGUMENT THE APPENDIX MAKES -- WRITE IT FIRST, THEN RUN THIS
#   The point of stating the theory before the run is that the number here is
#   CONFIRMATORY. If it is presented as the reason for the choice, a reviewer
#   will correctly read it as post-hoc.
#
#   The teacher f_u* is FROZEN: it is an already-trained expert of an old task
#   and no gradient ever reaches it. Only the student f_t moves. That asymmetry
#   in what is trainable is what makes the KL asymmetry meaningful:
#
#     * KL(teacher || student) -- the direction the method uses, and the one
#       written in main.tex Eq. (9)-(11) -- is MASS-COVERING. The expectation is
#       taken under the teacher's distribution, so the student is penalised
#       wherever the frozen sibling puts probability. It therefore ADDS a
#       constraint over exactly the region the teacher supports: on the
#       contested boundary the student cannot drop the old expert's answers,
#       which is the whole mechanism the regulariser is claimed to implement
#       (reclaim the region an old expert would have served, do not overwrite
#       it).
#
#     * KL(student || teacher) is MODE-SEEKING / zero-forcing. The expectation is
#       taken under the STUDENT's own distribution, so the penalty is carried by
#       mass the student already assigns. Teacher mass that the student already
#       assigns ~0 to costs nothing, and the student stays free to ignore it.
#       Against a frozen teacher this direction cannot enforce coverage of the
#       contested region at all: it only sharpens the student onto whichever
#       teacher mode it already agrees with. It is a legitimate regulariser --
#       it is simply not the constraint the paper claims.
#
#   PREDICTION to state before the run: the reverse arm should land closer to
#   the eta=0 rung ("+ Geometry weighting", Long O4 AP 80.78 / FT 0.27) than to
#   the Full row (AP 81.47 / FT 0.05), because it removes the coverage
#   constraint while keeping the cost. If it instead matches or beats Full, the
#   mechanism story in Section 3.4.2 is wrong and the appendix must say so
#   rather than bury the row.
#
# WHAT IS ALREADY IMPLEMENTED (no code change is needed to run this)
#   src/sigroute/expert/directed_teacher.py   dr_kl_token(..., direction=...)
#                                             DRConfig.kl_direction (default
#                                             "teacher_student")
#   src/sigroute/trainer/seq2seq.py:204-212   reads TBDPEN_T5_DR_KL_DIRECTION
#                                             and REJECTS any value outside
#                                             {teacher_student, student_teacher}
#   tests/test_kl_direction_and_presets.py    pins the default so an inherited
#                                             config cannot silently flip the
#                                             loss
#   The preflight below verifies that the trainer really reads that variable
#   before spending a bank. An environment variable no program reads is silently
#   ignored, and the result would be a second copy of the default run wearing a
#   reverse-KL run name -- the worst possible outcome for this item.
#
# RUN THIS CHEAPER ITEM FIRST
#   analysis/dr_gate_dist.py (item C2, GPU-light) dumps c, kappa and c*kappa.
#   The KL direction only ever acts on samples whose gate is open; if that mass
#   is a few percent of each batch, neither direction can move AP much and the
#   appendix should lead with the argument above plus the gate mass, using this
#   run only as a confirmation row.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (preflight, before any GPU)
#   1. a CUDA GPU (nvidia-smi); --allow-no-gpu overrides, --dry-run bypasses
#   2. a trainer that reads TBDPEN_T5_DR_KL_DIRECTION (checked explicitly)
#   3. <data-dir>/<benchmark>/<task>/train.json for all tasks of --order
#   4. <t5-configs>/gen_script_<bench>_<tag>_t5_configs/<task>/  for all tasks
#   5. <emb-root>/<model_short>/<benchmark>/<task>/train.npz for all tasks --
#      missing is not fatal but triggers the driver's GPU extract phase
#   6. one repo-root compat symlink -- see the LAYOUT COMPATIBILITY block in
#      appendix/runners/_t5_retrain_common.sh
#
# WHAT IS HELD FIXED
#   The published protocol from scripts/run_priority_experiments.sh:47-68,
#   copied into _t5_retrain_common.sh:t3_build_matched_env, including
#   DR_ETA=0.5, DR_TAU_G=0.8, DR_CONTROL=gated, DR_MODE=full. Only
#   TBDPEN_T5_DR_KL_DIRECTION moves. DR_MODE=full matters here: the "restricted"
#   mode distils a renormalised answer distribution through a different helper
#   (directed_reclaim_term_restricted) and this sweep would not describe it.
#
# WRITES
#   <out-dir>/t3c_<order>_s<seed>.json        machine-readable AP/FT per direction
#   <out-dir>/<run_name>_<phase>.log          full driver logs
#   outputs/logs_and_outputs/<run_name>/      the expert banks themselves
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT

ITEM="t3c"
PROTOCOL="t3c_reverse_kl_v1"
SWEEP_VAR="TBDPEN_T5_DR_KL_DIRECTION"
SWEEP_TAG="kl_"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${DIRECTIONS:=teacher_student,student_teacher}"
: "${SEED:=42}"
: "${MODEL:=google-t5/t5-large}"
: "${DATA_DIR:=${REPO_ROOT}/data/CL_Benchmark}"
: "${CONFIG:=${REPO_ROOT}/configs/t5_sepia_defaults.env}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/t3c}"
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

Usage: bash appendix/runners/t3c_reverse_kl.sh [options]

  --order ORDER        long_order3 | long_order4 | superni_order1 | superni_order2
                       (default: ${ORDER})
  --directions LIST    comma-separated, from {teacher_student, student_teacher}
                       (default: ${DIRECTIONS})
                       teacher_student = the method; one value = one bank = GPU
  --seed INT           run seed; also the router seed (default: ${SEED})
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
  --run-prefix STR     run-name prefix (default: ${RUN_PREFIX})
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
        --directions) DIRECTIONS="$2"; shift 2 ;;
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

t3_split_values "${DIRECTIONS}" "--directions"
for value in "${T3_VALUES[@]}"; do
    case "${value}" in
        teacher_student|student_teacher) ;;
        *) t3_die "--directions accepts only teacher_student and student_teacher (got '${value}')." \
                  "src/sigroute/trainer/seq2seq.py:208-212 raises on anything else." ;;
    esac
done

# The variable must actually be READ by the trainer. An env var nobody reads is
# silently ignored, and this item would then produce a second copy of the
# default run wearing a reverse-KL run name.
TRAINER_SRC="${REPO_ROOT}/src/sigroute/trainer/seq2seq.py"
TEACHER_SRC="${REPO_ROOT}/src/sigroute/expert/directed_teacher.py"
[[ -f "${TRAINER_SRC}" ]] || t3_die "missing trainer: ${TRAINER_SRC}"
[[ -f "${TEACHER_SRC}" ]] || t3_die "missing DR module: ${TEACHER_SRC}"
grep -q 'TBDPEN_T5_DR_KL_DIRECTION' "${TRAINER_SRC}" \
    || t3_die "${TRAINER_SRC} never reads TBDPEN_T5_DR_KL_DIRECTION." \
              "The flag would be silently ignored and both arms would train the" \
              "same loss. Land the kl_direction change (and its test) first."
grep -q 'kl_direction' "${TEACHER_SRC}" \
    || t3_die "${TEACHER_SRC} has no kl_direction plumbing (dr_kl_token / DRConfig)." \
              "Land the kl_direction change first; see tests/test_kl_direction_and_presets.py."

# sklearn k-means sits under the signature partition. Pinned to 1 thread for
# reduction-order determinism; the README says this is not optional on macOS.
: "${OMP_NUM_THREADS:=1}"
export OMP_NUM_THREADS
export KMP_DUPLICATE_LIB_OK=TRUE

t3_preflight
t3_build_matched_env
t3_print_plan

printf '[%s] INTERPRET, do not just execute. Compare each arm against BOTH published\n' "${ITEM}"
printf '[%s] Long-Sequence anchors: "+ Geometry weighting" (no DR at all)\n' "${ITEM}"
printf '[%s]   O4 AP 80.78 FT 0.27 | O3 AP 81.35 FT 0.22\n' "${ITEM}"
printf '[%s] and "+ Gated regularization (Full)" (mass-covering direction)\n' "${ITEM}"
printf '[%s]   O4 AP 81.47 FT 0.05 | O3 AP 82.05 FT 0.04\n' "${ITEM}"
printf '[%s] Stated prediction: the mode-seeking arm lands nearer the first pair.\n' "${ITEM}"

for value in "${T3_VALUES[@]}"; do
    t3_run_variant "${value}"
done

t3_collect_report

printf '\n[%s] If student_teacher matches or beats teacher_student, do NOT drop the row.\n' "${ITEM}"
printf '[%s] That outcome contradicts the mass-covering argument in Section 3.4.2 and\n' "${ITEM}"
printf '[%s] the appendix must report it as a negative result.\n' "${ITEM}"
