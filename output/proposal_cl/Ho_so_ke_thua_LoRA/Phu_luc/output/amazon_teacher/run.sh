#!/bin/bash
# Use from a new directory alongside yelp_amazon and ag128 for a fresh run.
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}"
export GAP_TMP="$AGWORK" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if ! test -x "$PY"; then
    uv venv --python 3.11 "$AGWORK/venv"
    uv pip install --python "$PY" -r ../ag128/requirements.txt
fi
mkdir -p predictions logs weights teachers shuffle/{predictions,logs,weights}
echo '*.npz' > shuffle/weights/.gitignore
echo '*.npz' > weights/.gitignore
"$PY" ../ag128/backbone.py
"$PY" ../yelp_amazon/restore.py
"$PY" ../yelp_amazon/confirm.py --prepare
"$PY" prepare.py
"$PY" experiment_pair.py
"$PY" summarize.py
"$PY" shuffle_train.py
"$PY" posthoc.py
"$PY" dashboard.py
