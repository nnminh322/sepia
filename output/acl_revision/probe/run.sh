#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}" GAP_TMP="$AGWORK"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$AGWORK/acl"
if [[ "${1:-}" == report ]]; then
    "$PY" score.py --report
    exit
fi
if [[ "${1:-}" != cached ]]; then "$PY" -u features.py; fi
"$PY" -u routes.py
"$PY" -u score.py
