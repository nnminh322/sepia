#!/usr/bin/env bash
# =============================================================================
# Appendix item T3-a -- sensitivity of the directed regulariser weight eta_DR.
#
# ############################################################################
# # COST: RETRAIN TIER. THIS SPENDS GPU TIME AND CANNOT BE MADE CHEAPER.     #
# #   one swept eta = one complete expert bank = 15 sequential LoRA expert   #
# #   trainings (Long Sequence: 10 epochs each) + one 15-round continual     #
# #   eval with generation. The default --etas 0.1,1.0 therefore costs       #
# #   2 expert-bank trainings = 30 expert trainings + 30 eval rounds,        #
# #   i.e. about twice one full run of scripts/run_t5_sepia_cl.sh.           #
# ############################################################################
#
# REVIEWER POINTS ANSWERED
#   * #1 weakness "Hyperparameter sensitivity and configuration space remain
#     under-explored" and, verbatim, "Ablating eta_DR in {0, 0.1, 0.5, 1.0, 2.0}
#     and reporting both AP and FT would reveal whether the regularization ever
#     becomes detrimental." Both AP and FT are reported by this runner.
#   * #2 weakness "the main text lacks a discussion on how sensitive the
#     competition-aware training is to the regularization weight eta_DR".
#   * #3 question 3 "how sensitive is the final AP to +-50% changes in eta_DR?"
#     -- {0.1, 1.0} brackets that interval generously; the literal +-50% points
#     are 0.25 and 0.75 and cost one bank each if a reviewer insists.
#   * #4 weakness 2 "sensitivity of key hyperparameters ... is relegated to the
#     appendix without main-paper visibility".
#
# WHY THE DEFAULT LIST IS ONLY TWO VALUES
#   Three of the five points reviewer #1 names already exist as published rows,
#   so only two need GPU:
#     eta = 0    IS the "+ Geometry weighting" rung of tab:expert-ablation.
#                That row is the DR-off configuration, and the DR term enters
#                the loss multiplied by eta, so eta=0 is exactly that rung:
#                    Long O4  AP 80.78  FT 0.27
#                    Long O3  AP 81.35  FT 0.22
#     eta = 0.5  IS the published "+ Gated regularization (Full)" row:
#                    Long O4  AP 81.47  FT 0.05
#                    Long O3  AP 82.05  FT 0.04
#   (Both tables are the commented tab:expert-ablation block in
#   writing/LaTeX/main.tex; the runs behind them are the ones
#   scripts/run_priority_experiments.sh t5 produces.)
#   New GPU points: 0.1 and 1.0 -> the four-point curve {0, 0.1, 0.5, 1.0}.
#   Reviewer #1's fifth point, eta = 2.0, is one more bank:
#       bash appendix/runners/t3a_eta_dr_sweep.sh --etas 0.1,1.0,2.0
#
#   Passing 0 explicitly is allowed but is NOT free and is NOT the published
#   row: it runs with TBDPEN_T5_DIRECTED_RECLAIM=1, so the teacher forward and
#   both gates are still computed and the term is then multiplied by zero. Use
#   it only as a parity check that should land on 80.78 (O4), never as a cheap
#   substitute for the published rung.
#
# RUN THIS CHEAPER ITEM FIRST -- IT DECIDES WHETHER T3-a IS WORTH THE GPU
#   analysis/dr_gate_dist.py (appendix item C2, GPU-light: one no-grad teacher
#   forward per stage, no training) dumps the empirical distribution of
#   c = b_prox, kappa, and the product c*kappa that multiplies the DR term
#   before eta. If that product concentrates near zero -- i.e. the gates admit
#   only a few percent of the batch -- then eta scales a term that is nearly
#   zero on most samples and the whole eta curve will be flat inside run-to-run
#   noise. Pair it with analysis/bootstrap_ci.py (item B3) on the existing
#   pred_cache to learn how large an AP delta is even resolvable at this sample
#   size. If the resolvable delta is larger than the spread C2 predicts, say so
#   in the appendix and do not spend the two banks.
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (preflight, before any GPU)
#   1. a CUDA GPU (nvidia-smi); --allow-no-gpu overrides, --dry-run bypasses
#   2. <data-dir>/<benchmark>/<task>/train.json for all 15 tasks of --order
#      (also exported as TBDPEN_T5_DR_SCHEMA_ROOT, which DR-v2 reads)
#   3. <t5-configs>/gen_script_<bench>_<tag>_t5_configs/<task>/  for all tasks
#   4. <emb-root>/<model_short>/<benchmark>/<task>/train.npz for all tasks.
#      MISSING IS NOT FATAL: the wrapped script then runs its GPU extract phase
#      first, which is extra cost. The preflight warns loudly instead of hiding
#      it. On this machine only data/embeddings_t5/t5-large/Long_Sequence exists.
#   5. one repo-root compat symlink the driver still needs -- see the
#      LAYOUT COMPATIBILITY block in appendix/runners/_t5_retrain_common.sh.
#   No pred_cache and no router checkpoint has to be copied in: this item
#   PRODUCES runs, it does not read an existing one.
#
# WHAT IS HELD FIXED
#   Everything else in the published protocol, spelled out in
#   _t5_retrain_common.sh:t3_build_matched_env (a copy of T5_FULL_ENV from
#   scripts/run_priority_experiments.sh:47-68), including DR_CONTROL=gated,
#   DR_MODE=full, DR_TAU_G=0.8, DR_KAPPA_FLOOR=0.0, DETERMINISTIC_ROUTE=1 and
#   the rank-8 copula router. Only TBDPEN_T5_DR_ETA moves.
#
#   Read t3b before quoting these numbers: DR_TAU_G=0.8 is the published value
#   and it is an undisclosed restriction of the teacher set. The eta curve is
#   measured under that restriction, exactly like the published rows.
#
# WRITES
#   <out-dir>/t3a_<order>_s<seed>.json        machine-readable AP/FT per eta
#   <out-dir>/<run_name>_<phase>.log          full driver logs
#   outputs/logs_and_outputs/<run_name>/      the expert banks themselves
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_ROOT

ITEM="t3a"
PROTOCOL="t3a_eta_dr_sweep_v1"
SWEEP_VAR="TBDPEN_T5_DR_ETA"
SWEEP_TAG="eta"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${ETAS:=0.1,1.0}"
: "${SEED:=42}"
: "${MODEL:=google-t5/t5-large}"
: "${DATA_DIR:=${REPO_ROOT}/data/CL_Benchmark}"
: "${CONFIG:=${REPO_ROOT}/configs/t5_sepia_defaults.env}"
: "${OUT_DIR:=${REPO_ROOT}/outputs/appendix/t3a}"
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

Usage: bash appendix/runners/t3a_eta_dr_sweep.sh [options]

  --order ORDER        long_order3 | long_order4 | superni_order1 | superni_order2
                       (default: ${ORDER}; the published eta anchors quoted in the
                       header are Long Sequence numbers)
  --etas LIST          comma-separated eta_DR values (default: ${ETAS})
                       one value = one expert bank = GPU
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
        --etas) ETAS="$2"; shift 2 ;;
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

t3_split_values "${ETAS}" "--etas"
for value in "${T3_VALUES[@]}"; do
    t3_is_float "${value}" \
        || t3_die "--etas takes non-negative decimals; got '${value}'." \
                  "seq2seq.py reads TBDPEN_T5_DR_ETA through a float parse."
done

# sklearn k-means sits under the signature partition. Pinned to 1 thread so the
# partition is reduction-order deterministic across machines (and because the
# README says this is not optional on macOS). Raise it deliberately if you want
# the driver's CPU-side work parallel: OMP_NUM_THREADS=8 bash ... .
: "${OMP_NUM_THREADS:=1}"
export OMP_NUM_THREADS
export KMP_DUPLICATE_LIB_OK=TRUE

t3_preflight
t3_build_matched_env
t3_print_plan

printf '[%s] PUBLISHED ANCHORS to assemble the full curve against (Long Sequence):\n' "${ITEM}"
printf '[%s]   eta=0.0  "+ Geometry weighting"        O4 AP 80.78 FT 0.27 | O3 AP 81.35 FT 0.22\n' "${ITEM}"
printf '[%s]   eta=0.5  "+ Gated regularization/Full" O4 AP 81.47 FT 0.05 | O3 AP 82.05 FT 0.04\n' "${ITEM}"
printf '[%s]   Those two rows are NOT re-run here unless you asked for them.\n' "${ITEM}"

for value in "${T3_VALUES[@]}"; do
    t3_run_variant "${value}"
done

t3_collect_report

printf '\n[%s] Assemble the appendix curve from the table above PLUS the two published\n' "${ITEM}"
printf '[%s] anchors. State in the caption that every row shares seed %s, the same\n' "${ITEM}" "${SEED}"
printf '[%s] frozen backbone, the same router and tau_g=0.8, and that AP/FT come from\n' "${ITEM}"
printf '[%s] a single run per point -- one seed is not a spread.\n' "${ITEM}"
