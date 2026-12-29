#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}"
export GAP_TMP="$AGWORK" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p features heads detail
if ! test -x "$PY"; then
  uv venv --python 3.11 "$AGWORK/venv"
  uv pip install --python "$PY" -r ../ag128/requirements.txt
fi
if [[ "${1:-}" != "--cached" ]]; then
  "$PY" ../ag128/backbone.py
  if ! test -f "$AGWORK/o4-direct.json"; then
    "$PY" ../o4_direct/lock.py
  fi
  "$PY" extract.py
fi
"$PY" train_heads.py
"$PY" evaluate_heads.py
"$PY" checks.py
"$PY" dashboard.py
