#!/usr/bin/env python3
"""
T5 SEPIA runner (old_idea.md): T-BDPEN energy router + geometry-guided seq2seq loss.

Thin entry wrapper: put TIL on sys.path (so ``import src.…`` resolves), chdir to TIL
(logs land under outputs/logs_and_outputs/), then call run_t5_sepia.main(). Geometry config is
passed via TBDPEN_T5_* env vars (set by the shell).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

TIL_DIR = Path(__file__).resolve().parents[1]        # repository root
if str(TIL_DIR) not in sys.path:
    sys.path.insert(0, str(TIL_DIR))


def main() -> None:
    os.chdir(str(TIL_DIR))
    import run_t5_sepia          # sepia/TIL/run_t5_sepia.py (root)
    run_t5_sepia.main()


if __name__ == "__main__":
    main()
