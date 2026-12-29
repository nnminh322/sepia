#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export GAP_TMP="$AGWORK" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PY:-$AGWORK/venv/bin/python}"
for p in encode_queries endpoints score stress_encode stress_score coverage coverage_score factors_encode factors field; do
    "$PY" -u "$p.py"
done
"$PY" -u field.py --decode
for p in field_score cross validate; do
    "$PY" -u "$p.py"
done
