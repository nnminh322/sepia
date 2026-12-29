#!/bin/bash
set -eu
cd "$(dirname "$0")"
D="${AGWORK:-$HOME/Library/Caches/sepia-ag128}/id_ext"
mkdir -p "$D"
fetch_file(){
  if [ ! -s "$D/$1" ]; then
    curl -fsSL --retry 3 "$2" -o "$D/$1.part"
    mv "$D/$1.part" "$D/$1"
  fi
}
fetch_file clinc_source.json https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json
for split in train test; do
  fetch_file bank_$split.csv "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/$split.csv"
  fetch_file mams_$split.xml "https://raw.githubusercontent.com/siat-nlp/MAMS-for-ABSA/master/data/MAMS-ACSA/raw/$split.xml"
done
for source in wnut17train.conll emerging.test.annotated; do
  fetch_file "$source" "https://raw.githubusercontent.com/leondz/emerging_entities_17/e52a2d2a71ac1a051ca2d532eef28653c5c02603/$source"
done
(cd "$D" && shasum -a 256 -c -) < sources.sha256
