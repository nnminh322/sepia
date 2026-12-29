#!/bin/bash
# Rebuild all outputs from the existing local T5-large MLX environment.
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
export PY="${PY:-$AGWORK/venv/bin/python}" Z="$AGWORK/ah"
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$Z" "$AGWORK/id_ext"
fetch_data() {
  if [ ! -s "$1" ]; then
    curl --retry 3 -fsSL "$2" -o "$1.part"
    mv "$1.part" "$1"
  fi
}
for f in id2label data_with_marker; do
  fetch_data "$Z/$f.json" "https://raw.githubusercontent.com/NLPWM-WHU/EoE-CRE/6b279b251c5a124c3711eeef2e806206f893fc00/datasets/FewRel/$f.json"
done
for split in train test; do
  fetch_data "$AGWORK/id_ext/bank_$split.csv" "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/$split.csv"
done
fetch_data "$AGWORK/id_ext/clinc_source.json" https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json
clang++ -std=c++17 -O3 -ffast-math -mcpu=native -dynamiclib pool.cpp -o "$Z/pool.dylib"
if [ "${REENCODE:-0}" = 1 ] || [ ! -s "$Z/few.npz" ] || [ ! -s "$Z/bank.npz" ] || [ ! -s "$Z/clinc.npz" ] || [ ! -s "$Z/few.bin" ] || [ ! -s "$Z/bank.bin" ] || [ ! -s "$Z/clinc.bin" ]; then
  "$PY" -u encode.py bank clinc few
fi
for script in fixed attention logistic_path refresh matched; do
  "$PY" -u "$script.py" bank clinc few
done
"$PY" -u ordered.py
"$PY" -u controls.py marker diff jpair
"$PY" -u rivals.py bank clinc few
"$PY" -u attention_rivals.py
"$PY" -u summarize.py
"$PY" chart.py
"$PY" paired.py
