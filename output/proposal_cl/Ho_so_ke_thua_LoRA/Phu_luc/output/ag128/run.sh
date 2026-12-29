#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export GAP_TMP="$AGWORK" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PY="${PY:-$AGWORK/venv/bin/python}"
cd "$here"
if ! test -x "$PY"; then
    uv venv --python 3.11 "$AGWORK/venv"
    uv pip install --python "$AGWORK/venv/bin/python" -r requirements.txt
fi
"$PY" backbone.py
"$PY" prepare.py
"$PY" verify_model.py
"$PY" teachers.py
"$PY" check_loss.py
"$PY" train.py
"$PY" evaluate.py
"$PY" train.py --arms C0
"$PY" evaluate.py --arms C0
"$PY" placebo.py
"$PY" evaluate.py --tasks amazon --arms H
"$PY" summary.py
"$PY" mechanism.py
"$PY" compare.py
"$PY" archive.py
