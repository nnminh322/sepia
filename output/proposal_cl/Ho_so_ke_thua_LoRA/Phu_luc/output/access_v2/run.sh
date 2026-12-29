#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="../access_v1${PYTHONPATH:+:$PYTHONPATH}"
if [ "${1:-}" = verify ]; then
    "$PY" measure.py
    exit
fi
if [ "${1:-}" != cached ]; then
    "$PY" spans.py mini t5
    "$PY" short.py
fi
for file in audit pilot compete results survival compare interval checks refine refinement sequence measure intervention pivot_summary; do
    "$PY" -u "$file.py"
done
