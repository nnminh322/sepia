#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export AGWORK="${AGWORK:-$HOME/Library/Caches/sepia-ag128}"
W="$AGWORK/access_v1"
mkdir -p "$W/mini"
fetch_file() {
  if [ ! -s "$W/$1" ]; then
    curl -fsSL --retry 3 "$2" -o "$W/$1.tmp"
    mv "$W/$1.tmp" "$W/$1"
  fi
}
for f in dev validation test; do
  fetch_file "$f.parquet" "https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/$f-00000-of-00001.parquet"
done
for f in train dev; do
  fetch_file "$f.jsonl" "https://raw.githubusercontent.com/text-machine-lab/quail/e2b0705a2099f44b60fad0bad5a947913b181bbd/quail_v1.3/json/$f.jsonl"
done
fetch_file sgd.tgz https://codeload.github.com/google-research-datasets/dstc8-schema-guided-dialogue/tar.gz/e852981ae34990f4358979625854259302feaa78
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors; do
  fetch_file mini/$f "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/$f"
done
(cd "$W"; shasum -a 256 -c -) < sources.sha256
(cd "$AGWORK"; shasum -a 256 -c -) < t5.sha256
if ! "$PY" -c 'import sys;sys.path.insert(0,sys.argv[1]);import pyarrow;assert pyarrow.__version__=="20.0.0"' "$W/dep" 2>/dev/null; then
  uv pip install --python "$PY" --target "$W/dep" --no-deps pyarrow==20.0.0
fi
