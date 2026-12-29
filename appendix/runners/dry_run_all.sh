#!/usr/bin/env bash
# =============================================================================
# Dry-run sweep: proves every runner and every analysis CLI is syntactically
# sound, parses its flags, and refuses cleanly when an artifact is missing.
#
# It starts NO training, NO generation and writes into no run directory. The
# only thing it can create is whatever a runner's own --dry-run path creates,
# which is nothing.
#
# Exit 0 = every probe green. Exit 1 = at least one probe red, and the failing
# command is echoed with its output.
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
PYTHON_BIN="${PYTHON_BIN:-python}"

RC=0
pass() { printf '  [ok  ] %s\n' "$1"; }
fail() { printf '  [FAIL] %s\n' "$1"; RC=1; }

probe() {                       # probe <label> <cmd...>
    local label="$1"; shift
    local out
    if out="$("$@" 2>&1)"; then
        pass "${label}"
    else
        fail "${label}"
        printf '%s\n' "${out}" | tail -6 | sed 's/^/         /'
    fi
}

echo "### 1. shell syntax (bash -n) -- every runner"
for f in "${SCRIPT_DIR}"/*.sh; do
    probe "bash -n $(basename "${f}")" bash -n "${f}"
done

echo
echo "### 2. runner --help -- must exit 0 and start no work"
before="$(find outputs -type d 2>/dev/null | sort)"
for f in "${SCRIPT_DIR}"/*.sh; do
    b="$(basename "${f}")"
    [[ "${b}" == "dry_run_all.sh" ]] && continue
    [[ "${b}" == _* ]] && continue          # sourced library, not executable
    probe "--help ${b}" bash "${f}" --help
done
after="$(find outputs -type d 2>/dev/null | sort)"
if [[ "${before}" == "${after}" ]]; then
    pass "--help created no directories"
else
    fail "--help created directories"
    diff <(printf '%s\n' "${before}") <(printf '%s\n' "${after}") | sed 's/^/         /'
fi

echo
echo "### 3. python analysis CLIs -- compile + --help"
for f in analysis/*.py src/sigroute/ablation/predict_ap.py \
         src/sigroute/ablation/router_build.py src/sigroute/ablation/ood_abstention.py \
         src/sigroute/embeddings/extract_t5.py; do
    [[ -f "${f}" ]] || continue
    probe "py_compile ${f}" "${PYTHON_BIN}" -m py_compile "${f}"
done
for f in analysis/gate_signal_agreement.py analysis/task_separability.py \
         analysis/bootstrap_ci.py analysis/trace_bwt_anatomy.py \
         analysis/routing_error_curve.py analysis/oracle_gap.py \
         analysis/cost_footprint.py analysis/copula_routing.py \
         analysis/copula_rank_mcnemar.py analysis/misroute_bank_swap.py \
         src/sigroute/embeddings/extract_t5.py; do
    [[ -f "${f}" ]] || continue
    probe "--help $(basename "${f}")" "${PYTHON_BIN}" "${f}" --help
done

echo
echo "### 4. refusal paths -- a missing artifact must fail LOUDLY, not silently"
miss="${REPO_ROOT}/outputs/appendix/_dry_run_missing"
if "${PYTHON_BIN}" analysis/routing_error_curve.py --run_dir "${miss}" \
        --order long_order4 --emb_dir "${miss}" --out /dev/null >/dev/null 2>&1; then
    fail "routing_error_curve accepted a missing run_dir"
else
    pass "routing_error_curve refuses a missing run_dir"
fi

echo
echo "### 5. repo gates"
probe "interface_lock" "${PYTHON_BIN}" verify/interface_lock.py --root .
probe "pytest" "${PYTHON_BIN}" -m pytest tests -q

echo
if [[ ${RC} -eq 0 ]]; then
    echo "########## DRY RUN: PASS ##########"
else
    echo "########## DRY RUN: FAIL ##########"
fi
exit "${RC}"
