#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
export PY="${PY:-$AGWORK/venv/bin/python}" GAP_TMP="$AGWORK" Z="$AGWORK/transfer4"
if [[ ! -x "$PY" ]];then PY=python3;fi
if [[ "${1:-report}" == train ]];then
  mkdir -p "$Z" pred runs
  "$PY" prepare.py
  "$PY" -u shuffle.py
  "$PY" -u baseline.py
  "$PY" -u heads.py
  "$PY" -u extra.py
  "$PY" -u cross.py
  "$PY" -u engine.py
  "$PY" -u probe.py
  "$PY" analysis.py --weights
else
  "$PY" analysis.py
fi
"$PY" report.py
"$PY" supplement.py
