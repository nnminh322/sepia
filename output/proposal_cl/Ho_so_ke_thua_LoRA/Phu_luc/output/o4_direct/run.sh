#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export GAP_TMP="$AGWORK" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PY="${PY:-$AGWORK/venv/bin/python}"
if ! test -x "$PY"; then
    uv venv --python 3.11 "$AGWORK/venv"
    uv pip install --python "$PY" -r ../ag128/requirements.txt
fi
mkdir -p logs predictions selection weights sensitivity
echo '*.npz' > weights/.gitignore
"$PY" ../ag128/backbone.py
"$PY" lock.py
"$PY" sweep.py
"$PY" summarize.py
"$PY" replicate.py
"$PY" sensitivity_table.py
"$PY" dashboard.py
