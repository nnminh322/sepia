#!/usr/bin/env bash
# SigRoute refactor safety net -- driver.
#
#   bash verify/run_all.sh baseline     # BEFORE touching anything
#   ... do a wave of the refactor ...
#   bash verify/run_all.sh check        # AFTER
#
# Both phases mirror the live working tree to ONE fixed absolute path ($TREE)
# and run every probe there.  The fixed path is mandatory, not cosmetic: the
# causal run contract hashes the *string* of TRACE_DATA_DIR and of the resolved
# ds_config, so a baseline taken at another path would differ for reasons that
# have nothing to do with the refactor.
#
# Nothing is ever written inside SRC.  git is never invoked, so .git and every
# uncommitted change in the working tree are untouched.
#
# Exit 0 = every probe green.  Exit 1 = at least one probe red.
set -uo pipefail

SRC="${SRC:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VDIR="${VDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
WORK="${WORK:-/tmp/sigroute_verify}"
TREE="$WORK/tree"                 # fixed -- do NOT parameterise per phase
PY="${PYTHON_BIN:-python3}"
MAP="${MAP:-$VDIR/rename_map.json}"

# Both are mandatory: without OMP_NUM_THREADS=1 sklearn/cluster/_kmeans.py
# segfaults inside pytest on this machine.
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

PHASE="${1:-}"
case "$PHASE" in
  baseline|check) ;;
  *) echo "usage: run_all.sh baseline | run_all.sh check" >&2; exit 2 ;;
esac
OUT="$WORK/$PHASE"
BASE="$WORK/baseline"
mkdir -p "$OUT"
[[ -f "$MAP" ]] || echo '{}' > "$MAP"

if [[ "$PHASE" == "check" && ! -d "$BASE/src_snapshot" ]]; then
    echo "no baseline at $BASE -- run 'bash verify/run_all.sh baseline' first" >&2
    exit 2
fi

# R-18: a stale .pyc hides the fact that a file moved and makes an import
# succeed for the wrong reason.
find "$SRC" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null

echo "### mirroring $SRC -> $TREE (fixed path)"
rm -rf "$TREE"; mkdir -p "$TREE"
(cd "$SRC" && tar cf - --exclude=.git --exclude=__pycache__ \
    --exclude=data/CL_Benchmark --exclude=data/TRACE-Benchmark \
    --exclude=gainlora --exclude=.pytest_cache .) \
    | (cd "$TREE" && tar xf -) || exit 2
# rouge/ (104 KB) is COPIED, not symlinked: it must resolve inside the mirror or
# baseline_metrics silently drops to the unstemmed fallback (R-6).  The two big
# frozen data trees and the orphan gainlora gitlink are symlinked instead.
for d in data/CL_Benchmark data/TRACE-Benchmark gainlora; do
    [[ -e "$TREE/$d" || ! -e "$SRC/$d" ]] || ln -s "$SRC/$d" "$TREE/$d"
done

RC=0
MISSING=()
run() {
    local label="$1"; shift
    echo; echo "=== $label ==="
    "$@"
    local r=$?
    [[ $r -eq 0 ]] || RC=1
    echo "-> exit $r"
}
optional() {                      # probe scheduled for a later wave
    local label="$1" script="$2"; shift 2
    if [[ -e "$VDIR/$script" ]]; then
        run "$label" "$@"
    else
        echo; echo "=== $label ==="
        echo "SKIPPED -- $VDIR/$script does not exist yet"
        MISSING+=("$script  ($label)")
    fi
}

run "R2 interface lock (configs/ + scripts/ + sepia_old/ *.sh, hashed on the REAL repo)" \
    "$PY" "$VDIR/interface_lock.py" --root "$SRC" --baseline "$VDIR/interface_before.sha256"

run "__file__ anchor audit (R-7)" \
    "$PY" "$VDIR/file_anchor_audit.py" --root "$TREE" --out "$OUT/anchors.json" \
        --map "$MAP" --ledger "$VDIR/accepted_structural.json" \
        $([[ "$PHASE" == "check" ]] && echo --baseline "$BASE/anchors.json")

# Run from OUTSIDE the tree on purpose: that is the invocation the root
# conftest.py exists to make work.
#
# pytest exits 0 when tests are skipped, so reading its exit code alone lets a
# disabled golden test through — the one failure mode this harness exists to
# stop.  Parse the summary line instead and fail on any skip, xfail, error or
# deselection.  The expected count is not pinned: batches legitimately add
# tests, and a hard number would only train the reader to edit the gate.
pytest_gate() {
    local log="$OUT/pytest.txt"
    env -C /tmp "$PY" -m pytest "$TREE/tests" -q -rs >"$log" 2>&1
    local rc=$? summary
    summary=$(grep -Eo '[0-9]+ (passed|failed|skipped|xfailed|xpassed|error[s]?|deselected)' "$log" | tr '\n' ' ')
    echo "  summary: ${summary:-<none parsed>}"
    if [[ $rc -ne 0 ]]; then
        echo "  pytest exit $rc"; tail -20 "$log"; return 1
    fi
    if grep -qE '[0-9]+ (failed|skipped|xfailed|xpassed|error|errors|deselected)' "$log"; then
        echo "  REFUSED: the suite must be all-passing with nothing skipped."
        grep -E '^(SKIPPED|ERROR|FAILED)' "$log" | head -20
        return 1
    fi
    grep -qE '[0-9]+ passed' "$log" || { echo "  REFUSED: no tests ran."; return 1; }
    return 0
}
run "pytest (invoked from /tmp; all must pass, none skipped)" pytest_gate

if [[ "$PHASE" == "check" ]]; then
    optional "AST equivalence (R1)" ast_equiv.py \
        "$PY" "$VDIR/ast_equiv.py" --before "$BASE/src_snapshot" --after "$TREE" \
            --map "$MAP" --json "$OUT/ast.json" --check-new-module-body \
            --ledger "$VDIR/accepted_structural.json"
    # ast_equiv treats every structural diff as a failure, which is right while a
    # batch is only supposed to move code.  Batches that rewrite docstrings or add
    # a read-only alias cannot reach zero, so the diffs are reviewed once and
    # written into a ledger; this gate then demands the set match exactly, so a
    # new or altered diff still fails.
    optional "structural diffs vs reviewed ledger" structural_ledger.py \
        "$PY" "$VDIR/structural_ledger.py" --ast "$OUT/ast.json" \
            --ledger "$VDIR/accepted_structural.json"
else
    echo; echo "=== AST equivalence (R1) ==="
    echo "not applicable in the baseline phase -- it compares baseline vs check"
fi
optional "pure-move byte ledger" move_ledger.py \
    "$PY" "$VDIR/move_ledger.py" --before "$BASE/src_snapshot" --after "$TREE" --map "$MAP"
optional "dead references + path literals" dead_refs.py \
    "$PY" "$VDIR/dead_refs.py" --root "$TREE" --map "$MAP" --json "$OUT/deadrefs.json"
optional "causal contract" contract_lock.py \
    "$PY" "$VDIR/contract_lock.py" snapshot --root "$TREE" --out "$OUT/contract.json"

if [[ "$PHASE" == "baseline" ]]; then
    # AST equivalence needs a frozen BEFORE tree at a stable path.
    rm -rf "$BASE/src_snapshot"; mkdir -p "$BASE/src_snapshot"
    (cd "$TREE" && tar cf - --exclude=data/CL_Benchmark --exclude=data/TRACE-Benchmark \
        --exclude=rouge --exclude=gainlora --exclude=__pycache__ .) \
        | (cd "$BASE/src_snapshot" && tar xf -)
    echo; echo "baseline sources frozen at $BASE/src_snapshot"
fi

if ((${#MISSING[@]})); then
    echo; echo "### probes NOT YET IMPLEMENTED (scheduled for later waves):"
    printf '  - %s\n' "${MISSING[@]}"
    echo "  a green run here does NOT cover what these would have covered."
fi

echo
echo "########## $PHASE OVERALL: $([[ $RC -eq 0 ]] && echo PASS || echo FAIL) ##########"
exit "$RC"
