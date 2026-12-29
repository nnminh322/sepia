#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../pdf ../../tmp/pdfs
tectonic preview.tex --outdir ../../tmp/pdfs
cp ../../tmp/pdfs/preview.pdf ../pdf/routing_access_appendix.pdf
