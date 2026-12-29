#!/usr/bin/env bash
# =============================================================================
# Appendix item T3-b -- does the undisclosed admissible-teacher gate tau_g
# matter? Supports the disclosure section (plan item A7).
#
# ############################################################################
# # COST: RETRAIN TIER. one swept tau_g = one complete expert bank = 15      #
# #   sequential LoRA expert trainings (Long Sequence: 10 epochs each) +     #
# #   one 15-round continual eval. The default --tau-gs 0.0,0.8 costs        #
# #   2 banks. The 0.8 arm REPRODUCES the published configuration; if the    #
# #   published run is already on the machine, `--tau-gs 0.0` spends one     #
# #   bank and the published Full row is the comparison. Re-running 0.8      #
# #   under this runner buys a same-machine, same-seed control and nothing   #
# #   else -- decide before paying for it.                                   #
# ############################################################################
#
# THE DISCLOSURE THIS SUPPORTS, STATED PLAINLY
#   ⚠ READ THIS FIRST: the code was realigned to the paper AFTER the published
#   tables were produced, so the direction of this item has flipped. It no longer
#   asks "does the undisclosed gate matter"; it asks "how far is the published
#   configuration from the objective the paper states".
#
#   Current defaults implement Eq. (10)-(13) as written, on BOTH backbones:
#       src/sigroute/trainer/seq2seq.py   tau_g=_ef("TBDPEN_T5_DR_TAU_G", 0.0)
#       src/sigroute/trainer/causal.py    dr_tau_g: float = 0.0
#       src/sigroute/expert/directed_teacher.py  DRConfig.tau_g = 0.0
#                                                DRConfig.kl_norm = "batch"
#   tau_g = 0 admits every u < t, so u* is the argmax of S_u over all previous
#   tasks; kl_norm = "batch" is E-hat_B, the mean over the same minibatch as the
#   base loss.
#
#   The PUBLISHED T5-Large numbers were not produced under those defaults.
#   Every one of them -- Table 1, both ladders, the cross-ablation, the expert
#   ablation, the SuperNI ladder -- was produced with
#       A_t = { u < t : g_ut >= 0.8 },  g_ut = sum_m pi_{t,m} max_j w_{(u,j),(t,m)}
#   (the trainer's default was 0.8 at the time, scripts/run_t5_sepia_cl.sh never
#   overrode it, and scripts/run_priority_experiments.sh:64 pins the same value),
#   AND with the DR term divided by the number of open gates rather than by the
#   batch size. Old tasks below the threshold were never teachers, and the
#   teacher forward for those pairs was skipped entirely.
#
#   Neither g_ut nor A_t appears anywhere in writing/LaTeX/main.tex or the
#   supplementary, and Eq. 13 is written as a minibatch average. So the published
#   runs implement something the paper does not describe, and the current code
#   implements the paper but does not reproduce the published tables.
#
#   TO REPRODUCE THE PUBLISHED CONFIGURATION you now need BOTH switches:
#       TBDPEN_T5_DR_TAU_G=0.8  TBDPEN_T5_DR_NORM=gated
#   This runner sweeps only the first. Until it also pins the second, its 0.8 arm
#   is "published tau_g under the paper's normalization", which is a third
#   configuration and not the published one -- set TBDPEN_T5_DR_NORM=gated in the
#   environment when you want the true reproduction arm.
#
#   THIS RUNNER PRODUCES THE NUMBER THAT SHOWS WHETHER THE RESTRICTION MATTERS.
#   It is what lets the appendix write "disclosing the gate does not move the
#   result by more than X" instead of asserting that it does not.
#
# RUN THIS CHEAPER ITEM FIRST -- IT CAN MAKE THE RETRAIN UNNECESSARY
#   analysis/directional_risk.py accepts --dr_tau_g and, for every round t and
#   every u < t, reconstructs the round-specific controller and emits both
#   g_ut and an `eligible` flag (analysis/directional_risk.py:191-206). With
#   --routing_only it needs no GPU and no expert weights -- only the per-round
#   router checkpoints and the train/test embeddings, both of which the finished
#   published run already has. Run it twice on the SAME run, once with
#   --dr_tau_g 0.8 and once with --dr_tau_g 0.0, and diff the `eligible` column:
#     * if the two admissible sets are IDENTICAL on this order, the gate removed
#       nothing, the retrain below cannot show a difference, and the appendix
#       should report the pair count instead of burning two banks;
#     * if it removes many pairs, that count is the headline of the disclosure
#       and this retrain quantifies what those pairs were worth.
#   Do that first. It costs minutes.
#
# REVIEWER POINTS
#   No reviewer asked -- none of them has the code. This is a self-report. It is
#   also the item most likely to be found by a reader after release, which is
#   why the plan ranks it second among the retrain items.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (preflight, before any GPU)
#   1. a CUDA GPU (nvidia-smi); --allow-no-gpu overrides, --dry-run bypasses
#   2. <data-dir>/<benchmark>/<task>/train.json for all tasks of --order
#      (also exported as TBDPEN_T5_DR_SCHEMA_ROOT, which DR-v2 reads)
#   3. <t5-configs>/gen_script_<bench>_<tag>_t5_configs/<task>/  for all tasks
#   4. <emb-root>/<model_short>/<benchmark>/<task>/train.npz for all tasks --
#      missing is not fatal but triggers the driver's GPU extract phase; the
#      preflight warns instead of hiding the cost. On this machine only
#      data/embeddings_t5/t5-large/Long_Sequence exists.
#   5. one repo-root compat symlink the driver still needs -- see the
#      LAYOUT COMPATIBILITY block in appendix/runners/_t5_retrain_common.sh.
#
# WHAT IS HELD FIXED
#   The published protocol from scripts/run_priority_experiments.sh:47-68,
#   copied into _t5_retrain_common.sh:t3_build_matched_env, including
#   DR_ETA=0.5, DR_CONTROL=gated, DR_MODE=full, DR_KAPPA_FLOOR=0.0 and the
#   rank-8 copula router. Only TBDPEN_T5_DR_TAU_G moves.
#
# WRITES
#   <out-dir>/t3b_<order>_s<seed>.json        machine-readable AP/FT per tau_g
#   <out-dir>/<run_name>_<phase>.log          full driver logs
#   outputs/logs_and_outputs/<run_name>/      the expert banks themselves
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT

ITEM="t3b"
PROTOCOL="t3b_tau_g_ablation_v1"
SWEEP_VAR="TBDPEN_T5_DR_TAU_G"
SWEEP_TAG="taug"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${TAU_GS:=0.0,0.8}"
: "${SEED:=42}"
: "${MODEL:=google-t5/t5-large}"
: "${DATA_DIR:=${REPO_ROOT}/data/CL_Benchmark}"
: "${CONFIG:=${REPO_ROOT}/configs/t5_sepia_defaults.env}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/t3b}"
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

Usage: bash appendix/runners/t3b_tau_g_ablation.sh [options]

  --order ORDER        long_order3 | long_order4 | superni_order1 | superni_order2
                       (default: ${ORDER})
  --tau-gs LIST        comma-separated tau_g values (default: ${TAU_GS})
                       0.0 = Eq. (10)-(11) as written; 0.8 = every published
                       T5 number. One value = one expert bank = GPU.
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
  --no-compat-links    refuse to create the repo-root compat symlink; the
                       preflight then fails instead of the driver failing at
                       round 2
  --allow-no-gpu       proceed without nvidia-smi (this will crawl)
  --dry-run            print the plan and the driver commands; trains nothing
  -h, --help           this text
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDER="$2"; shift 2 ;;
        --tau-gs) TAU_GS="$2"; shift 2 ;;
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

t3_split_values "${TAU_GS}" "--tau-gs"
for value in "${T3_VALUES[@]}"; do
    t3_is_float "${value}" \
        || t3_die "--tau-gs takes decimals in [0,1]; got '${value}'." \
                  "g_ut is a convex combination of copula weights, so a value" \
                  "above 1 empties A_t on every round and disables DR silently."
done

# sklearn k-means sits under the signature partition (and g_ut is computed from
# that partition's components). Pinned to 1 thread for reduction-order
# determinism; the README says this is not optional on macOS.
: "${OMP_NUM_THREADS:=1}"
export OMP_NUM_THREADS
export KMP_DUPLICATE_LIB_OK=TRUE

t3_preflight
t3_build_matched_env
t3_print_plan

printf '[%s] REFERENCE: the published Full rows were produced at tau_g=0.8 --\n' "${ITEM}"
printf '[%s]   Long O4 AP 81.47 FT 0.05 | Long O3 AP 82.05 FT 0.04\n' "${ITEM}"
printf '[%s] The tau_g=0.0 arm below is the paper objective as written. Report BOTH.\n' "${ITEM}"

for value in "${T3_VALUES[@]}"; do
    t3_run_variant "${value}"
done

t3_collect_report

printf '\n[%s] For the appendix: pair this table with the pair-level count from\n' "${ITEM}"
printf '[%s]   analysis/directional_risk.py --dr_tau_g 0.8   vs   --dr_tau_g 0.0\n' "${ITEM}"
printf '[%s] (the eligible column). The count says how many (u,t) teacher pairs the\n' "${ITEM}"
printf '[%s] gate removed; this table says what removing them was worth. Neither\n' "${ITEM}"
printf '[%s] number alone answers the disclosure.\n' "${ITEM}"
