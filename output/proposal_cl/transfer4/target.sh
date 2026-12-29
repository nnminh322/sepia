#!/bin/bash
set -eu
"$PY" -u engine.py >> "$Z/target.log" 2>&1
