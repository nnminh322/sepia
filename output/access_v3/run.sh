#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="../access_v1:../access_v2${PYTHONPATH:+:$PYTHONPATH}"
if [ "${1:-}" != verify ]; then
    "$PY" replay.py
    "$PY" ablate.py
    "$PY" risk.py
fi
"$PY" report.py
"$PY" verify.py
"$PY" contrasts.py
"$PY" sensitivity.py
