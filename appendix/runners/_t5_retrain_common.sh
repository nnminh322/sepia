#!/usr/bin/env bash
# =============================================================================
# Shared plumbing for the Tier-3 (RETRAIN) appendix runners:
#     t3a_eta_dr_sweep.sh      t3b_tau_g_ablation.sh
#     t3c_reverse_kl.sh        t3d_dr_gate_controls.sh
#
# This file is a LIBRARY. It is sourced, never executed, and it is deliberately
# NOT named t3*.sh so nobody mistakes it for a runner.
#
# WHY IT EXISTS: all four T3 items are the same experiment with one environment
# variable moved. They must share the preflight and the matched-environment
# block verbatim, because the entire value of a T3 number is that it is
# comparable to the PUBLISHED rows and to the other T3 rows. Four independent
# copies of a 200-line preflight would drift, and a drifted copy produces a
# number that looks like a control and is not one.
#
# WHAT THE MATCHED ENVIRONMENT IS: a copy of the T5_FULL_ENV block in
# scripts/run_priority_experiments.sh:47-68 -- the invocation that produced the
# published T5-Large rows -- minus the one variable each runner sweeps. Every
# value in it equals the ordinary config default; they are spelled out because
# an inherited shell environment would otherwise silently unmatch a control.
# If scripts/run_priority_experiments.sh ever changes, this block must be
# re-synced BY HAND. There is no automatic check, and nothing will warn you.
#
# LAYOUT COMPATIBILITY (the reason this file is longer than it looks):
#   scripts/run_t5_sepia_cl.sh used to hard-code the PRE-REFACTOR layout in
#   three places, and this library papered over all three with repo-root compat
#   symlinks. Two of them are gone: the driver now honours
#       T5_CONFIGS  (default <repo>/data/t5_configs)
#       EMB_ROOT    (default <repo>/data/embeddings_t5, exported onward as
#                    TBDPEN_T5_EMBEDDING_DIR)
#   so t3_run_variant passes both explicitly instead. A symlink that has to
#   exist in the repo root is not a fix; an environment override is.
#
#   The third was the run root: the driver READ "<repo>/logs_and_outputs/<run>"
#   while its training WROTE "outputs/logs_and_outputs/<run>", so round 2 died
#   with "[ERROR] training router source missing for task 2" after a full task
#   of GPU time. Both sides now go through the driver's own RUN_ROOT
#   (<repo>/outputs), so that link is gone too -- and it could no longer even be
#   created: <repo>/logs_and_outputs already exists as a REAL directory holding
#   the .run_seed markers the old read path left behind. Nothing here creates
#   repo-root links any more; --no-compat-links is retained as an accepted
#   no-op, and t3_link_compat is kept unused for the next driver regression.
#
#   If you still have a stale <repo>/logs_and_outputs from before the refactor,
#   it is dead weight now: nothing reads it. Merge anything you care about into
#   <repo>/outputs/logs_and_outputs and delete it.
#
# COST: everything that sources this file trains LoRA expert banks on a GPU.
# Read the per-item header before spending anything.
# =============================================================================

# State accumulated across variants (arrays: bash 3.2 safe, always guarded by a
# length check before "${arr[@]}" because `set -u` + empty array is an error
# there).
T3_RUN_VALUES=()
T3_RUN_NAMES=()
T3_CREATED_LINKS=()
T3_PHASE_LIST=()
T3_MATCHED_ENV=()
T3_TASKS=()

# ---- messaging -------------------------------------------------------------
t3_die() {
    printf '[ERROR] %s\n' "$1" >&2
    shift
    while [[ $# -gt 0 ]]; do
        printf '        %s\n' "$1" >&2
        shift
    done
    exit 2
}

t3_say() {
    printf '[%s] %s\n' "${ITEM}" "$1"
}

t3_rule() {
    printf -- '---------------------------------------------------------------------------\n'
}

# ---- value -> filesystem-safe tag ------------------------------------------
# 0.1 -> 0p1 ; -1.0 -> m1p0 ; student_teacher -> student_teacher
t3_tag() {
    printf '%s' "$1" | sed -e 's/^-/m/' -e 's/\./p/g' -e 's/[^A-Za-z0-9_]/_/g'
}

t3_is_float() {
    local re='^[0-9]+([.][0-9]+)?$'
    [[ "$1" =~ $re ]]
}

# ---- comma list -> T3_VALUES array, rejecting empties ----------------------
t3_split_values() {
    local csv="$1" flag="$2" item
    local -a raw
    T3_VALUES=()
    IFS=',' read -r -a raw <<< "${csv}"
    if [[ ${#raw[@]} -gt 0 ]]; then
        for item in "${raw[@]}"; do
            if [[ -n "${item}" ]]; then
                T3_VALUES+=("${item}")
            fi
        done
    fi
    if [[ ${#T3_VALUES[@]} -eq 0 ]]; then
        t3_die "${flag} resolved to an empty list (got '${csv}')."
    fi
}

# ---- order resolution (single source of truth: src/sigroute/ablation/config) -
# Sets: ORDER (normalised), T3_TASKS, T3_N_TASKS, T3_LAST_TASK, T3_BENCHMARK,
#       T3_BENCH_TAG, T3_ORDER_TAG, T3_EPOCHS.
t3_resolve_order() {
    local info tasks_str
    if ! info="$(REPO_ROOT="${REPO_ROOT}" "${PYTHON_BIN}" - "${ORDER}" <<'PY'
import os
import sys

sys.path.insert(0, os.environ["REPO_ROOT"])
from src.sigroute.ablation.config import ORDERS, normalize_order

try:
    name = normalize_order(sys.argv[1])
except ValueError as exc:
    raise SystemExit(str(exc))
print(name)
print(" ".join(ORDERS[name]))
PY
    )"; then
        t3_die "--order '${ORDER}' is not a known order." \
               "valid: long_order3, long_order4, superni_order1, superni_order2" \
               "(see ORDERS / ORDER_ALIASES in src/sigroute/ablation/config.py)"
    fi
    ORDER="${info%%$'\n'*}"
    tasks_str="${info#*$'\n'}"
    read -r -a T3_TASKS <<< "${tasks_str}"
    T3_N_TASKS=${#T3_TASKS[@]}
    if [[ "${T3_N_TASKS}" -lt 2 ]]; then
        t3_die "order ${ORDER} resolved to ${T3_N_TASKS} task(s); DR needs at least two."
    fi
    T3_LAST_TASK="${T3_TASKS[$((T3_N_TASKS - 1))]}"
    case "${ORDER}" in
        long_order3)    T3_BENCHMARK="Long_Sequence"; T3_BENCH_TAG="long";    T3_ORDER_TAG="order3"; T3_EPOCHS="${LONG_EPOCHS:-10}" ;;
        long_order4)    T3_BENCHMARK="Long_Sequence"; T3_BENCH_TAG="long";    T3_ORDER_TAG="order4"; T3_EPOCHS="${LONG_EPOCHS:-10}" ;;
        superni_order1) T3_BENCHMARK="SuperNI";       T3_BENCH_TAG="superni"; T3_ORDER_TAG="order1"; T3_EPOCHS="${SUPERNI_EPOCHS:-30}" ;;
        superni_order2) T3_BENCHMARK="SuperNI";       T3_BENCH_TAG="superni"; T3_ORDER_TAG="order2"; T3_EPOCHS="${SUPERNI_EPOCHS:-30}" ;;
        *) t3_die "cannot map order ${ORDER} to a benchmark directory" ;;
    esac
}

# ---- one compat symlink ----------------------------------------------------
# $1 link path, $2 target dir, $3 one-line reason (printed on refusal).
t3_link_compat() {
    local link="$1" target="$2" why="$3" current resolved

    if [[ ! -d "${target}" ]]; then
        t3_die "compat link target does not exist: ${target}" "${why}"
    fi
    resolved="$(cd "${target}" && pwd)"

    if [[ -L "${link}" ]]; then
        current="$(cd "${link}" 2>/dev/null && pwd || true)"
        if [[ "${current}" != "${resolved}" ]]; then
            t3_die "${link} already links to ${current:-<broken>}, not to ${resolved}." \
                   "Remove it, or point the corresponding flag at ${current:-<its target>}."
        fi
        t3_say "compat link already correct: ${link} -> ${current}"
        return 0
    fi
    if [[ -e "${link}" ]]; then
        current="$(cd "${link}" 2>/dev/null && pwd || true)"
        if [[ "${current}" != "${resolved}" ]]; then
            t3_die "${link} already exists as a real path (${current:-not a directory})," \
                   "but it must resolve to ${resolved}." \
                   "${why}" \
                   "Leaving it in place would send the driver's reads and writes to two" \
                   "different trees, which fails at round 2 after a task of GPU time." \
                   "Remove it if it is empty/stale, or move its contents into ${resolved}."
        fi
        t3_say "compat path already correct (real directory): ${link}"
        return 0
    fi
    if [[ "${COMPAT_LINKS}" != "1" ]]; then
        t3_die "${link} does not exist and --no-compat-links was given." "${why}"
    fi
    if [[ "${DRY_RUN}" == "1" ]]; then
        t3_say "DRY-RUN: would create compat link ${link} -> ${resolved}"
        return 0
    fi
    ln -s "${resolved}" "${link}"
    T3_CREATED_LINKS+=("${link}")
    t3_say "created compat link ${link} -> ${resolved}  (untracked; never commit it)"
}

# ---- preflight -------------------------------------------------------------
# Every path is named and checked BEFORE any GPU time is spent.
t3_preflight() {
    local task missing_emb=0

    WRAPPED="${REPO_ROOT}/scripts/run_t5_sepia_cl.sh"
    RUN_ROOT="${REPO_ROOT}/outputs/logs_and_outputs"
    MODEL_SHORT="${MODEL%/}"
    MODEL_SHORT="${MODEL_SHORT##*/}"

    command -v "${PYTHON_BIN}" >/dev/null 2>&1 \
        || t3_die "python interpreter not found: ${PYTHON_BIN}" "pass --python /path/to/python"

    [[ -f "${WRAPPED}" ]] \
        || t3_die "missing the driver this runner wraps: ${WRAPPED}"
    [[ -f "${CONFIG}" ]] \
        || t3_die "missing config: ${CONFIG}" "pass --config <a *.env under configs/>"

    t3_resolve_order

    # data -----------------------------------------------------------------
    [[ -d "${DATA_DIR}/${T3_BENCHMARK}" ]] \
        || t3_die "missing benchmark data: ${DATA_DIR}/${T3_BENCHMARK}" \
                  "pass --data-dir <CL_Benchmark root>" \
                  "(the wrapped script also exports it as TBDPEN_T5_DR_SCHEMA_ROOT, which DR reads)"
    for task in "${T3_TASKS[@]}"; do
        [[ -f "${DATA_DIR}/${T3_BENCHMARK}/${task}/train.json" ]] \
            || t3_die "missing training split: ${DATA_DIR}/${T3_BENCHMARK}/${task}/train.json"
    done

    # task configs ---------------------------------------------------------
    T3_CONFIG_BASE="${T5_CONFIG_ROOT}/gen_script_${T3_BENCH_TAG}_${T3_ORDER_TAG}_t5_configs"
    [[ -d "${T3_CONFIG_BASE}" ]] \
        || t3_die "missing task-config root: ${T3_CONFIG_BASE}" \
                  "the wrapped script passes <root>/<task> as --task_config_dir"
    for task in "${T3_TASKS[@]}"; do
        [[ -d "${T3_CONFIG_BASE}/${task}" ]] \
            || t3_die "missing task config dir: ${T3_CONFIG_BASE}/${task}"
    done

    # embeddings -----------------------------------------------------------
    # These are an INPUT to the signature fit and to the DR gates. If they are
    # absent the wrapped script silently switches on its GPU extract phase, so
    # say so loudly rather than letting that cost appear from nowhere.
    T3_EMB_BENCH_DIR="${EMB_ROOT}/${MODEL_SHORT}/${T3_BENCHMARK}"
    for task in "${T3_TASKS[@]}"; do
        if [[ ! -f "${T3_EMB_BENCH_DIR}/${task}/train.npz" ]]; then
            missing_emb=$((missing_emb + 1))
        fi
    done
    if [[ "${missing_emb}" -gt 0 ]]; then
        printf '[WARN] ===========================================================\n' >&2
        printf '[WARN] %d/%d task train embeddings are missing under\n' "${missing_emb}" "${T3_N_TASKS}" >&2
        printf '[WARN]   %s\n' "${T3_EMB_BENCH_DIR}" >&2
        printf '[WARN] The wrapped script will therefore run its GPU extract phase\n' >&2
        printf '[WARN] over the whole %s benchmark before training starts. That is\n' "${T3_BENCHMARK}" >&2
        printf '[WARN] extra GPU time nobody asked for. Copy the cache from the\n' >&2
        printf '[WARN] machine that produced the published runs, or accept it.\n' >&2
        printf '[WARN] ===========================================================\n' >&2
    fi

    # GPU ------------------------------------------------------------------
    # This is a retrain-tier runner. On a CPU-only box it does not fail, it
    # crawls, which is worse than failing.
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        if [[ "${ALLOW_NO_GPU}" == "1" || "${DRY_RUN}" == "1" ]]; then
            t3_say "no nvidia-smi found; continuing because --allow-no-gpu / --dry-run was given"
        else
            t3_die "nvidia-smi not found: this is a RETRAIN-tier runner and needs a GPU." \
                   "It trains ${T3_N_TASKS} LoRA experts per swept value, ${T3_EPOCHS} epochs each." \
                   "Use --dry-run to validate the plan here, or --allow-no-gpu if you mean it."
        fi
    fi

    # run root (see the file header) ----------------------------------------
    # Three repo-root compat symlinks used to be created here (t5_configs,
    # embeddings_t5, logs_and_outputs), all of them working around pre-refactor
    # paths in the driver. The driver now takes T5_CONFIGS / EMB_ROOT from the
    # environment (t3_run_variant passes them) and reads its runs through its
    # own RUN_ROOT, so nothing is linked any more.
    mkdir -p "${RUN_ROOT}"
    mkdir -p "${OUT_DIR}"

    # A dry run is not free of side effects: the driver's seed marker is written
    # BEFORE its own DRY_RUN check. It lands in the run root, not in the repo
    # root, so it is no longer able to block anything -- but say where it is.
    if [[ "${DRY_RUN}" == "1" ]]; then
        printf '[WARN] --dry-run still lets the driver create\n' >&2
        printf '[WARN]   %s/<run_name>/.run_seed\n' "${RUN_ROOT}" >&2
        printf '[WARN] as a REAL directory (its seed marker is written before its own\n' >&2
        printf '[WARN] DRY_RUN check, scripts/run_t5_sepia_cl.sh:199). Undo with:\n' >&2
        printf '[WARN]   rm -rf %s/<run_name>\n' "${RUN_ROOT}" >&2
    fi

    # phases ----------------------------------------------------------------
    case "${PHASE}" in
        train) T3_PHASE_LIST=(train) ;;
        eval)  T3_PHASE_LIST=(eval) ;;
        all)   T3_PHASE_LIST=(train eval) ;;
        *) t3_die "--phase must be train, eval or all (got '${PHASE}')." ;;
    esac
}

# ---- matched environment ---------------------------------------------------
# Copied from scripts/run_priority_experiments.sh:47-68 (T5_FULL_ENV), minus the
# swept variable, which each runner appends per value. Do not "clean this up":
# every entry is here so an inherited shell cannot unmatch a control.
t3_build_matched_env() {
    T3_MATCHED_ENV=(
        SEED="${SEED}" BSZ=16 GA=2 EVAL_EVERY=1 BF16=0 GRAD_CKPT=0
        TBDPEN_T5_K=5 TBDPEN_T5_TOPOLOGY_K=8 TBDPEN_T5_TIL_DEGRADATION=0
        TBDPEN_T5_SHRINKAGE=ss_diag TBDPEN_T5_SCORE=student_t
        TBDPEN_T5_ROUTER_MODE=copula TBDPEN_T5_COPULA_RANK=8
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
        TBDPEN_T5_ROUTER_SEED="${SEED}"
    )
}

# ---- the plan, printed before anything is spent ----------------------------
t3_print_plan() {
    local value tag run
    t3_rule
    t3_say "order=${ORDER} (${T3_N_TASKS} tasks, ${T3_BENCHMARK}, ${T3_EPOCHS} epochs/task)"
    t3_say "seed=${SEED}  model=${MODEL}  phases='${T3_PHASE_LIST[*]}'  dry_run=${DRY_RUN}"
    t3_say "sweeping ${SWEEP_VAR} over: ${T3_VALUES[*]}"
    t3_say "data_dir=${DATA_DIR}"
    t3_say "emb_dir=${T3_EMB_BENCH_DIR}"
    t3_say "task_configs=${T3_CONFIG_BASE}"
    t3_say "out_dir=${OUT_DIR}"
    t3_rule
    for value in "${T3_VALUES[@]}"; do
        tag="$(t3_tag "${value}")"
        run="${RUN_PREFIX}_${ORDER}_${SWEEP_TAG}${tag}_s${SEED}"
        if [[ -f "${RUN_ROOT}/${run}/final_results.json" ]]; then
            t3_say "  ${SWEEP_VAR}=${value} -> ${run}   [final_results.json ALREADY present; the wrapped script's smart-skip will reuse it]"
        elif [[ -d "${RUN_ROOT}/${run}" ]]; then
            t3_say "  ${SWEEP_VAR}=${value} -> ${run}   [run dir exists; completed rounds will be skipped]"
        else
            t3_say "  ${SWEEP_VAR}=${value} -> ${run}   [new: ${T3_N_TASKS} expert trainings]"
        fi
    done
    printf '[%s] GPU COST: %d expert-bank training(s) = %d LoRA expert trainings, %d eval round(s).\n' \
        "${ITEM}" "${#T3_VALUES[@]}" "$(( ${#T3_VALUES[@]} * T3_N_TASKS ))" \
        "$(( ${#T3_VALUES[@]} * T3_N_TASKS ))"
    t3_rule
}

# ---- one swept value = one complete expert bank ----------------------------
t3_run_variant() {
    local value="$1"
    local tag run phase log
    local -a cmd
    tag="$(t3_tag "${value}")"
    run="${RUN_PREFIX}_${ORDER}_${SWEEP_TAG}${tag}_s${SEED}"
    T3_RUN_VALUES+=("${value}")
    T3_RUN_NAMES+=("${run}")

    printf '\n'
    t3_rule
    t3_say "variant ${SWEEP_VAR}=${value}   run_name=${run}"
    t3_say "run dir ${RUN_ROOT}/${run}"
    t3_rule

    for phase in "${T3_PHASE_LIST[@]}"; do
        log="${OUT_DIR}/${run}_${phase}.log"
        # The swept assignment comes AFTER the matched block on the same `env`
        # command line, so it is the one that takes effect.
        # T5_CONFIGS/EMB_ROOT replace the pre-refactor repo-root compat symlinks:
        # the driver defaults them to data/, and these forward --t5-configs /
        # --emb-root when the caller points them somewhere else.
        cmd=(
            env "T5_CONFIGS=${T5_CONFIG_ROOT}" "EMB_ROOT=${EMB_ROOT}"
            "${T3_MATCHED_ENV[@]}" "${SWEEP_VAR}=${value}"
            bash "${WRAPPED}"
            --order "${ORDER}"
            --model "${MODEL}"
            --data_dir "${DATA_DIR}"
            --config "${CONFIG}"
            --run_name "${run}"
            --seed "${SEED}"
            --gpu_ids "${GPU_IDS}"
            --phase "${phase}"
        )
        if [[ "${DRY_RUN}" == "1" ]]; then
            cmd+=( --dry_run )
        fi
        printf '\n[%s] $ ' "${ITEM}"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        "${cmd[@]}" 2>&1 | tee "${log}"
        t3_say "phase=${phase} log=${log}"
    done
}

# ---- collect AP/FT for every variant, print a table, write the JSON report --
t3_collect_report() {
    local summary="${OUT_DIR}/${ITEM}_${ORDER}_s${SEED}.json"
    local pairs="" idx link

    idx=0
    while [[ ${idx} -lt ${#T3_RUN_NAMES[@]} ]]; do
        pairs="${pairs}${pairs:+ }${T3_RUN_VALUES[${idx}]}=${T3_RUN_NAMES[${idx}]}"
        idx=$((idx + 1))
    done

    T3_ITEM="${ITEM}" T3_PROTOCOL="${PROTOCOL}" T3_ORDER="${ORDER}" \
    T3_SEED="${SEED}" T3_SWEEP_VAR="${SWEEP_VAR}" T3_RUN_ROOT="${RUN_ROOT}" \
    T3_PAIRS="${pairs}" T3_PHASES_ENV="${T3_PHASE_LIST[*]}" T3_MODEL="${MODEL}" \
    T3_DATA_DIR="${DATA_DIR}" T3_CONFIG="${CONFIG}" T3_EMB_DIR="${T3_EMB_BENCH_DIR}" \
    T3_DRY_RUN="${DRY_RUN}" \
        "${PYTHON_BIN}" - "${summary}" <<'PY'
import json
import os
import sys

out = sys.argv[1]
item = os.environ["T3_ITEM"]
run_root = os.environ["T3_RUN_ROOT"]
phases = os.environ["T3_PHASES_ENV"].split()
dry_run = os.environ["T3_DRY_RUN"] == "1"

rows = []
missing = []
for chunk in os.environ["T3_PAIRS"].split():
    value, run = chunk.split("=", 1)
    path = os.path.join(run_root, run, "final_results.json")
    row = {
        "value": value,
        "run_name": run,
        "run_dir": os.path.abspath(os.path.join(run_root, run)),
        "final_results": os.path.abspath(path),
    }
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as stream:
            res = json.load(stream)
        for key in ("AP", "FT", "FWT", "BWT"):
            row[key] = res.get(key)
        row["completed"] = bool(res.get("completed", False))
    else:
        row["completed"] = False
        missing.append(path)
    rows.append(row)


def cell(row, key):
    value = row.get(key)
    if isinstance(value, (int, float)):
        return "%9.4f" % value
    return "%9s" % "--"


header = "%-20s %9s %9s %9s %9s  %s" % ("value", "AP", "FT", "FWT", "BWT", "run_name")
print()
print("[%s] %s sweep on %s (seed %s)"
      % (item, os.environ["T3_SWEEP_VAR"], os.environ["T3_ORDER"], os.environ["T3_SEED"]))
print(header)
print("-" * len(header))
for row in rows:
    print("%-20s %s %s %s %s  %s" % (
        row["value"], cell(row, "AP"), cell(row, "FT"),
        cell(row, "FWT"), cell(row, "BWT"), row["run_name"],
    ))

report = {
    "protocol": os.environ["T3_PROTOCOL"],
    "item": item,
    "order": os.environ["T3_ORDER"],
    "seed": int(os.environ["T3_SEED"]),
    "swept_variable": os.environ["T3_SWEEP_VAR"],
    "phases": phases,
    "dry_run": dry_run,
    "model": os.environ["T3_MODEL"],
    "data_dir": os.path.abspath(os.environ["T3_DATA_DIR"]),
    "config": os.path.abspath(os.environ["T3_CONFIG"]),
    "emb_dir": os.path.abspath(os.environ["T3_EMB_DIR"]),
    "run_root": os.path.abspath(run_root),
    "variants": rows,
}
out_dir = os.path.dirname(out)
if out_dir:
    os.makedirs(out_dir, exist_ok=True)
with open(out, "w", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2, ensure_ascii=False)
print("\n[%s] wrote %s" % (item, out))

if missing and "eval" in phases and not dry_run:
    print("[%s] MISSING final_results.json for %d variant(s):" % (item, len(missing)),
          file=sys.stderr)
    for path in missing:
        print("        %s" % path, file=sys.stderr)
    print("[%s] Those variants have NO measurement. Do not put them in a table."
          % item, file=sys.stderr)
    raise SystemExit(1)
PY

    if [[ ${#T3_CREATED_LINKS[@]} -gt 0 ]]; then
        printf '\n'
        t3_say "compat symlinks created by this run (untracked; delete when done):"
        for link in "${T3_CREATED_LINKS[@]}"; do
            printf '        rm %s\n' "${link}"
        done
    fi
}
