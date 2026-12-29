#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}" GAP_TMP="$AGWORK"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash run.sh "${1:-}"
if [[ "${1:-}" == report ]]; then
    "$PY" contract.py --report
    "$PY" diagnostic.py --report
    "$PY" decode_probe.py --report
else
    "$PY" -u contract.py
    "$PY" -u diagnostic.py
    "$PY" -u decode_probe.py
    "$PY" -u timer.py
    "$PY" splits.py
    "$PY" coverage.py
fi
"$PY" verify.py
