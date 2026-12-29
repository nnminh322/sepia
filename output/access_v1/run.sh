#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
if [ "${1:-}" = verify ]; then "$PY" verify.py; exit; fi
bash fetch.sh
"$PY" prep.py
cmp trace_sources.csv trace_locked.csv
for b in t5 mini; do
  "$PY" -u features.py "$b"
  "$PY" -u scoring.py "$b"
done
for script in reference stream competition matched position sensitivity summarize verify; do
  "$PY" -u "$script.py"
done
