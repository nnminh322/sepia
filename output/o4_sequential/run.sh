#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}"
export GAP_TMP="$AGWORK" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mode="${1:-all}"
case "$mode" in
    all|learn)
        "$PY" -u stream.py
        "$PY" -u recheck.py
        if [[ "$mode" == learn ]]; then exit 0; fi
        ;;
    reference|report) ;;
    *) echo 'Usage: ./run.sh [all|learn|reference|report]' >&2; exit 2 ;;
esac
if [[ "$mode" != report ]]; then
    "$PY" -u historical.py
fi
"$PY" -u analyse.py
"$PY" -u validate.py
"$PY" -u dashboard.py
if command -v node >/dev/null; then node check_ui.js; fi
