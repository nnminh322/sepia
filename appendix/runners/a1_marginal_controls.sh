#!/usr/bin/env bash
# =============================================================================
# Appendix item A1 — "Marginal Family and Shrinkage Controls".
#
# Reviewer point answered: #1 and #4 both ask why the score uses a Student-t
#   marginal rather than a Gaussian, and whether the SS-diagonal shrinkage is
#   doing the work. The answer is a three-row routing-only table:
#       default          Student-t + ss_diag shrinkage   (statistical_k5)
#       gaussian_k5      Gaussian  + ss_diag shrinkage
#       student_k5_no_shrinkage   Student-t, shrinkage disabled
#   Same frozen T5 embeddings, same k-means seed, same K, same score-only
#   routing path; only the marginal assumption moves.
#
# COST: 0-GPU. No LoRA expert is trained, nothing is decoded. The suite fits
#   signatures from the cached train embeddings and scores the cached test
#   embeddings on CPU. Wall-clock is minutes, not hours.
#
# WHAT THIS WRAPPER IS FOR: scripts/run_appendix_marginal_controls.sh is the
#   real runner and is NOT modified here. It still defaults to the layout from
#   before the directory refactor:
#       DATA_DIR   = <repo>/CL_Benchmark        -> now <repo>/data/CL_Benchmark
#       RESULT_DIR = <repo>/results/...         -> now <repo>/outputs/results/...
#   Both are plain environment overrides, so this wrapper exports the corrected
#   values and runs it.
#
#   The embedding directory used to be un-overridable, so this wrapper created
#   the compat symlink <repo>/embeddings_t5 -> <emb-dir> to satisfy the extract
#   preflight of scripts/run_t5_sepia_cl.sh, which hard-coded the pre-refactor
#   root. That driver now reads an overridable
#       EMB_ROOT (default <repo>/data/embeddings_t5, exported onward as
#                 TBDPEN_T5_EMBEDDING_DIR)
#   so this wrapper exports --emb-dir as EMB_ROOT instead, and the symlink is
#   OFF by default. Pass --emb-link only if you are driving an older checkout.
#   A repo-root symlink somebody has to remember to make (or delete) is not a
#   fix; an environment override is.
#
#   ONE path is still not redirectable, and --emb-dir does not change it:
#       entrypoints/run_t5_ablation_study.py:103,124,162  ROOT/"data/embeddings_t5"
#   is hard-coded, and that is the copy router_build actually fits signatures
#   from. Pointing --emb-dir anywhere other than <repo>/data/embeddings_t5
#   therefore moves the preflight and the extract phase but NOT the fit; this
#   wrapper says so rather than pretending otherwise.
#
#   HONEST NOTE about the optional link: it is NOT gitignored. .gitignore's
#   pattern is `embeddings_t5/` -- directory-only -- and git classifies a
#   symlink as a file, so `<repo>/embeddings_t5` shows up as an untracked entry
#   in `git status`. Never commit it. Remove it when the run is done:
#       rm <repo>/embeddings_t5
#
# ARTIFACTS THAT MUST BE PRESENT BEFORE THIS CAN RUN (checked by the preflight):
#   1. <emb-dir>/t5-large/<benchmark>/<task>/train.npz   for all 15 tasks
#      On this machine only data/embeddings_t5/t5-large/Long_Sequence exists,
#      and it holds train.npz only -- which is exactly what A1 needs. SuperNI
#      embeddings have to be copied from the GPU machine first.
#   2. <data-dir>/<benchmark>/<task>/{train,dev,test}.json  (static preflight of
#      the ablation suite reads every one of them).
#   3. <repo>/data/t5_configs/gen_script_<bench>_<tag>_t5_configs/<task>/*.json
#   No pred_cache and no per-round router checkpoint is needed: A1 never
#   computes AP/FT.
#
# PARITY CHECK (the whole point of running this again): the default row must
#   reproduce 390 routing errors, i.e. the rank-0 entry of the paper's router
#   table. The two logs already in outputs/results/appendix_marginal_controls/
#   were produced with DRY_RUN=1 and contain no measurement, so the three
#   numbers in the commented block of main.tex are currently unsourced.
#
# Usage examples:
#   bash appendix/runners/a1_marginal_controls.sh --dry-run
#   bash appendix/runners/a1_marginal_controls.sh --order long_order4
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${PYTHON_BIN:=python}"
: "${ORDER:=long_order4}"
: "${SEED:=42}"
: "${MODEL:=/kaggle/input/datasets/natmin322/t5-large}"
: "${PREFIX:=sigroute_appendix_marginals}"
: "${GPU_IDS:=0}"
: "${DATA_DIR:=${REPO_ROOT}/data/CL_Benchmark}"
: "${EMB_DIR:=${REPO_ROOT}/data/embeddings_t5}"
: "${RESULT_DIR:=${REPO_ROOT}/outputs/results/appendix_marginal_controls}"
: "${CONFIG:=${REPO_ROOT}/configs/t5_sepia_defaults.env}"
: "${DRY_RUN:=0}"
: "${EXPECT_DEFAULT_ERRORS:=390}"
# was 1: the compat symlink existed only for the driver's pre-refactor
# EMB_ROOT, which is an environment override now (exported below).
: "${EMB_LINK:=0}"
: "${DEFAULT_ROW:=1}"

WRAPPED="${REPO_ROOT}/scripts/run_appendix_marginal_controls.sh"
SUITE="${REPO_ROOT}/entrypoints/run_t5_ablation_study.py"
DEFAULT_VARIANT="statistical_k5"

usage() {
    sed -n '2,68p' "$0"
    cat <<USAGE

Usage: bash appendix/runners/a1_marginal_controls.sh [options]

  --order ORDER                 long_order3 | long_order4      (default: ${ORDER})
                                the wrapped script accepts no other order
  --seed INT                    run + router seed              (default: ${SEED})
  --model PATH                  basename must be t5-large      (default: ${MODEL})
  --data-dir DIR                CL_Benchmark root              (default: ${DATA_DIR})
  --emb-dir DIR                 embedding ROOT holding <model_short>/<benchmark>/<task>/<split>.npz
                                (default: ${EMB_DIR})
                                NOTE: this is the root, one level ABOVE the
                                --emb_dir/--emb-dir of the analysis scripts.
                                It is exported as EMB_ROOT, which redirects the
                                extract phase but NOT the hard-coded
                                data/embeddings_t5 of run_t5_ablation_study.py.
  --result-dir DIR              where the per-variant logs land (default: ${RESULT_DIR})
  --config PATH                 defaults .env, sourced wholesale (default: ${CONFIG})
  --expect-default-errors INT   assert the default row's routing errors; 0 disables
                                (default: ${EXPECT_DEFAULT_ERRORS})
  --skip-default-row            do not run ${DEFAULT_VARIANT}; disables the parity check
  --emb-link                    create the legacy <repo>/embeddings_t5 compat symlink
                                (only needed against a checkout whose driver still
                                hard-codes the pre-refactor embedding root)
  --no-emb-link                 never create it (the default)
  --python BIN                  python interpreter             (default: ${PYTHON_BIN})
  --dry-run                     print the plan; fits nothing, measures nothing
  -h, --help                    this text
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --order) ORDER="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --emb-dir) EMB_DIR="$2"; shift 2 ;;
        --result-dir) RESULT_DIR="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --expect-default-errors) EXPECT_DEFAULT_ERRORS="$2"; shift 2 ;;
        --skip-default-row) DEFAULT_ROW=0; shift ;;
        --emb-link) EMB_LINK=1; shift ;;
        --no-emb-link) EMB_LINK=0; shift ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[ERROR] unknown option: %s\n' "$1" >&2; usage; exit 2 ;;
    esac
done

case "${ORDER}" in
    long_order3) BENCHMARK="Long_Sequence"; ORDER_TAG="order3"; BENCH_TAG="long" ;;
    long_order4) BENCHMARK="Long_Sequence"; ORDER_TAG="order4"; BENCH_TAG="long" ;;
    *)
        printf '[ERROR] --order must be long_order3 or long_order4 (got %s).\n' "${ORDER}" >&2
        printf '        scripts/run_appendix_marginal_controls.sh rejects every other order,\n' >&2
        printf '        and the 390-error parity value is a Long Sequence number.\n' >&2
        exit 2
        ;;
esac

MODEL_SHORT="${MODEL%/}"; MODEL_SHORT="${MODEL_SHORT##*/}"
if [[ "${MODEL_SHORT}" != "t5-large" ]]; then
    printf '[ERROR] --model basename must be t5-large; got %s (from %s).\n' "${MODEL_SHORT}" "${MODEL}" >&2
    printf '        entrypoints/run_t5_ablation_study.py locks this suite to google-t5/t5-large.\n' >&2
    exit 2
fi

# ── preflight: every path named before any work happens ──────────────────────
for required in "${WRAPPED}" "${SUITE}" "${CONFIG}"; do
    if [[ ! -f "${required}" ]]; then
        printf '[ERROR] missing required file: %s\n' "${required}" >&2
        exit 2
    fi
done
if [[ ! -d "${DATA_DIR}/${BENCHMARK}" ]]; then
    printf '[ERROR] missing benchmark data directory: %s\n' "${DATA_DIR}/${BENCHMARK}" >&2
    printf '        pass --data-dir pointing at the CL_Benchmark root.\n' >&2
    exit 2
fi

TASKS=()
while IFS= read -r task; do
    TASKS+=("${task}")
done < <("${PYTHON_BIN}" -c 'import sys; sys.path.insert(0, sys.argv[1]); from src.sigroute.ablation.config import ORDERS, normalize_order; print("\n".join(ORDERS[normalize_order(sys.argv[2])]))' "${REPO_ROOT}" "${ORDER}")
if [[ ${#TASKS[@]} -eq 0 ]]; then
    printf '[ERROR] could not resolve the task list for %s via %s\n' "${ORDER}" "${PYTHON_BIN}" >&2
    exit 2
fi

EMB_BENCH_DIR="${EMB_DIR}/${MODEL_SHORT}/${BENCHMARK}"
for task in "${TASKS[@]}"; do
    if [[ ! -f "${EMB_BENCH_DIR}/${task}/train.npz" ]]; then
        printf '[ERROR] missing frozen train embedding: %s\n' "${EMB_BENCH_DIR}/${task}/train.npz" >&2
        printf '        A1 fits signatures from the train cache. Copy the whole\n' >&2
        printf '        %s tree from the GPU machine, or pass --emb-dir.\n' "${BENCHMARK}" >&2
        exit 2
    fi
    if [[ ! -f "${DATA_DIR}/${BENCHMARK}/${task}/train.json" ]]; then
        printf '[ERROR] missing benchmark split: %s\n' "${DATA_DIR}/${BENCHMARK}/${task}/train.json" >&2
        exit 2
    fi
    if [[ -z "${MISSING_TEST_EMB:-}" && ! -f "${EMB_BENCH_DIR}/${task}/test.npz" ]]; then
        MISSING_TEST_EMB="${EMB_BENCH_DIR}/${task}/test.npz"
    fi
done

# The routing score itself is computed on the TEST split
# (_ensure_router_test_embeddings in entrypoints/run_t5_ablation_study.py). When
# that cache is absent the suite does not fail: it shells out to
# src/sigroute/embeddings/extract_t5.py, which needs the real T5-Large weights
# and a GPU. That is fine on the GPU machine and fatal on a laptop, so say it
# now rather than twenty minutes in. This is a warning, not an error: refusing
# would break the legitimate GPU-machine workflow.
if [[ -n "${MISSING_TEST_EMB:-}" ]]; then
    printf '[a1] WARNING: no test-split embedding cache, first missing:\n'
    printf '[a1]   %s\n' "${MISSING_TEST_EMB}"
    printf '[a1] The run will therefore invoke extract_t5.py, which requires the T5-Large\n'
    printf '[a1] weights at --model and a GPU. On a CPU-only machine copy the test.npz\n'
    printf '[a1] files from the GPU machine first; A1 is only 0-GPU once they exist.\n'
fi

TASK_CONFIG_ROOT="${REPO_ROOT}/data/t5_configs/gen_script_${BENCH_TAG}_${ORDER_TAG}_t5_configs"
if [[ ! -d "${TASK_CONFIG_ROOT}" ]]; then
    printf '[ERROR] missing task-config root: %s\n' "${TASK_CONFIG_ROOT}" >&2
    printf '        the ablation suite validates every <task>/{train,dev,test}_tasks.json under it.\n' >&2
    exit 2
fi

# ── optional compat symlink for a pre-refactor driver (off by default) ───────
# The driver takes EMB_ROOT from the environment now (exported below), so the
# absence of <repo>/embeddings_t5 is the normal, correct state.
LEGACY_EMB="${REPO_ROOT}/embeddings_t5"
if [[ "${EMB_LINK}" != "1" && ! -e "${LEGACY_EMB}" ]]; then
    :   # nothing to reconcile: no legacy root, and none is wanted
elif [[ "${EMB_DIR}" != "${LEGACY_EMB}" ]]; then
    if [[ -L "${LEGACY_EMB}" ]]; then
        CURRENT_TARGET="$(cd "$(dirname "${LEGACY_EMB}")" && cd "$(readlink "${LEGACY_EMB}")" 2>/dev/null && pwd || true)"
        RESOLVED_EMB="$(cd "${EMB_DIR}" && pwd)"
        if [[ "${CURRENT_TARGET}" != "${RESOLVED_EMB}" ]]; then
            printf '[ERROR] %s already links to %s, not to %s.\n' \
                "${LEGACY_EMB}" "${CURRENT_TARGET:-<broken>}" "${RESOLVED_EMB}" >&2
            printf '        Remove it or pass --emb-dir %s.\n' "${CURRENT_TARGET:-<target>}" >&2
            exit 2
        fi
        printf '[a1] compat symlink already correct: %s -> %s\n' "${LEGACY_EMB}" "${CURRENT_TARGET}"
    elif [[ -e "${LEGACY_EMB}" ]]; then
        if [[ -f "${LEGACY_EMB}/${MODEL_SHORT}/${BENCHMARK}/${TASKS[0]}/train.npz" ]]; then
            printf '[a1] legacy embedding root exists and is populated: %s\n' "${LEGACY_EMB}"
        else
            printf '[ERROR] %s exists but does not hold %s/%s/%s/train.npz.\n' \
                "${LEGACY_EMB}" "${MODEL_SHORT}" "${BENCHMARK}" "${TASKS[0]}" >&2
            printf '        scripts/run_t5_sepia_cl.sh hard-codes that path for the extract\n' >&2
            printf '        preflight. Remove or populate it, then rerun.\n' >&2
            exit 2
        fi
    elif [[ "${EMB_LINK}" == "1" ]]; then
        if [[ "${DRY_RUN}" == "1" ]]; then
            printf '[a1] DRY-RUN: would create compat symlink %s -> %s\n' "${LEGACY_EMB}" "${EMB_DIR}"
        else
            ln -s "${EMB_DIR}" "${LEGACY_EMB}"
            printf '[a1] created compat symlink %s -> %s (no file was edited)\n' \
                "${LEGACY_EMB}" "${EMB_DIR}"
            printf '[a1] NOTE: this link is NOT gitignored (.gitignore has the directory-only\n'
            printf '[a1]       pattern `embeddings_t5/`), so it will appear as untracked in\n'
            printf '[a1]       `git status`. Never commit it. Undo with:  rm %s\n' "${LEGACY_EMB}"
        fi
    else
        # Unreachable: the guard above already skipped the whole block when the
        # legacy root is absent and unwanted. This used to be a hard error
        # ("--no-emb-link was given"), which is wrong now that EMB_ROOT is an
        # ordinary environment override.
        :
    fi
fi

mkdir -p "${RESULT_DIR}"

# sklearn k-means sits under the signature partition; on macOS these two are not
# optional (see README section 2).
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE

printf '[a1] order=%s seed=%s dry_run=%s\n' "${ORDER}" "${SEED}" "${DRY_RUN}"
printf '[a1] data_dir=%s\n' "${DATA_DIR}"
printf '[a1] emb_dir=%s\n' "${EMB_BENCH_DIR}"
printf '[a1] result_dir=%s\n' "${RESULT_DIR}"

# ── the two marginal controls, via the existing (unmodified) script ──────────
# EMB_ROOT replaces the old <repo>/embeddings_t5 compat symlink: the driver
# reads it from the environment and exports it as TBDPEN_T5_EMBEDDING_DIR.
printf '\n[a1] $ %s\n' "DRY_RUN=${DRY_RUN} PYTHON_BIN=${PYTHON_BIN} MODEL=${MODEL} ORDER=${ORDER} SEED=${SEED} PREFIX=${PREFIX} GPU_IDS=${GPU_IDS} DATA_DIR=${DATA_DIR} EMB_ROOT=${EMB_DIR} CONFIG=${CONFIG} RESULT_DIR=${RESULT_DIR} bash ${WRAPPED}"
DRY_RUN="${DRY_RUN}" \
PYTHON_BIN="${PYTHON_BIN}" \
MODEL="${MODEL}" \
ORDER="${ORDER}" \
SEED="${SEED}" \
PREFIX="${PREFIX}" \
GPU_IDS="${GPU_IDS}" \
DATA_DIR="${DATA_DIR}" \
EMB_ROOT="${EMB_DIR}" \
CONFIG="${CONFIG}" \
RESULT_DIR="${RESULT_DIR}" \
    bash "${WRAPPED}"

# ── the default row, so the parity value exists at all ───────────────────────
# The wrapped script deliberately runs only the two controls. The Student-t +
# shrinkage reference row is the separate `statistical_k5` variant of the same
# harness, with byte-identical COMMON_ARGS.
DEFAULT_LOG="${RESULT_DIR}/${ORDER}_${DEFAULT_VARIANT}_s${SEED}.log"
if [[ "${DEFAULT_ROW}" == "1" ]]; then
    SUITE_ARGS=(
        --order "${ORDER}"
        --stage prepare
        --prefix "${PREFIX}"
        --model "${MODEL}"
        --config "${CONFIG}"
        --data-dir "${DATA_DIR}"
        --gpu-ids "${GPU_IDS}"
        --seed "${SEED}"
        --residual-max-samples 500
        --ablation "${DEFAULT_VARIANT}"
    )
    if [[ "${DRY_RUN}" == "1" ]]; then
        SUITE_ARGS+=(--dry-run)
    fi
    printf '\n[a1] $ %s %s %s\n' "${PYTHON_BIN}" "${SUITE}" "${SUITE_ARGS[*]}"
    "${PYTHON_BIN}" "${SUITE}" "${SUITE_ARGS[@]}" 2>&1 | tee "${DEFAULT_LOG}"
    printf '[a1] default-row log=%s\n' "${DEFAULT_LOG}"
else
    printf '\n[a1] --skip-default-row: the %s reference row was NOT run.\n' "${DEFAULT_VARIANT}"
fi

# ── parity gate on the default row ───────────────────────────────────────────
printf '\n===========================================================================\n'
printf '[a1] PARITY REQUIREMENT — read before touching supplementary.tex\n'
printf '  The default row (Student-t marginal + SS-diagonal shrinkage, variant\n'
printf '  %s) MUST reproduce 390 routing errors on %s. That is the\n' "${DEFAULT_VARIANT}" "${ORDER}"
printf '  rank-0 entry of the paper router table, so it is the only anchor that\n'
printf '  ties this rerun to the published numbers.\n'
printf '  If it does not reproduce, the three numbers in the commented block of\n'
printf '  main.tex (the 390 / 388 / 390 triple) are NOT reproduced by this repo\n'
printf '  and MUST NOT be pasted into the appendix. Report the measured triple\n'
printf '  instead, or drop the subsection.\n'
printf '===========================================================================\n'

if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[a1] DRY-RUN: nothing was measured, so the parity check was not evaluated.\n'
    exit 0
fi
if [[ "${DEFAULT_ROW}" != "1" ]]; then
    printf '[a1] parity check SKIPPED (--skip-default-row).\n'
    exit 0
fi
if [[ "${EXPECT_DEFAULT_ERRORS}" == "0" ]]; then
    printf '[a1] parity check DISABLED (--expect-default-errors 0).\n'
    exit 0
fi

MEASURED_LINE="$(sed -n -E "s/^${DEFAULT_VARIANT}: routing_accuracy=[0-9.]+% errors=([0-9]+)\/([0-9]+)$/\1 \2/p" "${DEFAULT_LOG}" | tail -n 1)"
if [[ -z "${MEASURED_LINE}" ]]; then
    printf '[ERROR] could not parse "%s: ... errors=<N>/<M>" out of %s.\n' \
        "${DEFAULT_VARIANT}" "${DEFAULT_LOG}" >&2
    printf '        The run produced no [ablation-router-ready] measurement, so the\n' >&2
    printf '        390-error parity check could not be evaluated. Do not paste the\n' >&2
    printf '        main.tex numbers into the appendix on the strength of this log.\n' >&2
    exit 1
fi
MEASURED_ERRORS="${MEASURED_LINE%% *}"
MEASURED_TOTAL="${MEASURED_LINE##* }"
if [[ "${MEASURED_ERRORS}" != "${EXPECT_DEFAULT_ERRORS}" ]]; then
    printf '[ERROR] PARITY FAILED: %s produced %s/%s routing errors, expected %s.\n' \
        "${DEFAULT_VARIANT}" "${MEASURED_ERRORS}" "${MEASURED_TOTAL}" "${EXPECT_DEFAULT_ERRORS}" >&2
    printf '        This rerun does NOT reproduce the rank-0 entry of the paper router\n' >&2
    printf '        table. The commented main.tex triple must NOT be pasted into the\n' >&2
    printf '        appendix. Either explain the divergence or report the new triple.\n' >&2
    exit 1
fi
printf '[a1] PARITY OK: %s = %s/%s routing errors, matching the rank-0 entry.\n' \
    "${DEFAULT_VARIANT}" "${MEASURED_ERRORS}" "${MEASURED_TOTAL}"
printf '[a1] Copy the final [ablation-router-ready] JSON record from each of:\n'
printf '     %s\n' "${DEFAULT_LOG}"
printf '     %s\n' "${RESULT_DIR}/${ORDER}_gaussian_k5_s${SEED}.log"
printf '     %s\n' "${RESULT_DIR}/${ORDER}_student_k5_no_shrinkage_s${SEED}.log"
