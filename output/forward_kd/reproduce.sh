#!/bin/bash
# Run from any directory. Requires uv, curl and shasum.
# Writes only aggregate CSVs next to this script. Caches and models are temporary.
set -euo pipefail
cd "$(dirname "$0")"
sandbox="$(mktemp -d "${TMPDIR:-/tmp}/forward-kd.XXXXXX")"
trap 'rm -rf -- "$sandbox"' EXIT
uv venv --python 3.11 "$sandbox/venv"
python_bin="$sandbox/venv/bin/python"
uv pip install --python "$python_bin" torch==2.16.0 transformers==4.57.3 safetensors==0.8.0 numpy==2.4.6 scipy==1.17.1
mkdir -p "$sandbox/bert"
(
    cd "$sandbox/bert"
    for name in model.safetensors config.json vocab.txt; do
        curl -fLsS --retry 2 "https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f/$name" -o "$name"
    done
    shasum -a 256 -c <<'HASH'
508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39  config.json
7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414  model.safetensors
07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3  vocab.txt
HASH
)
"$python_bin" -B toy.py
"$python_bin" -B prepare.py "$sandbox/bert" "$sandbox/data.pt"
for study in pilot online conditional crossover; do
    "$python_bin" -B "$study.py" "$sandbox/data.pt"
done
"$python_bin" -B summary.py
"$python_bin" -B prepare.py "$sandbox/bert" "$sandbox/multi.pt" --multiclass
"$python_bin" -B multiclass.py "$sandbox/multi.pt"
"$python_bin" -B time_cpu.py "$sandbox/data.pt"
