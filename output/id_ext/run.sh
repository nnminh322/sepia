#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
PY="${PY:-$AGWORK/venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
if [ "${1:-}" = check ]; then python3 check.py; exit; fi
bash fetch.sh
for f in prepare mams wnut encode prompt score diagnose competition stream sig check; do
    "$PY" -u "$f.py"
done
python3 report.py
