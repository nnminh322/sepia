#!/usr/bin/env python3
"""Remove raw text fields from an existing TRACE embedding cache.

The strict SigRoute TRACE worker needs only ``embeddings``, ``task_names``, and
``sample_ids``. Older extractors also wrote gold ``labels`` and optionally
``prompts`` into each NPZ. This utility removes those fields without loading a
model or recomputing an embedding, so a previously extracted cache can remain
usable under the no-old-text protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TEXT_KEYS = frozenset({"labels", "prompts"})
REQUIRED_KEYS = frozenset({"embeddings", "task_names", "sample_ids"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding_dir", type=Path, required=True)
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Report archives that still contain raw text without rewriting them.",
    )
    return parser.parse_args()


def update_sidecar_metadata(npz_path: Path) -> None:
    sidecar = npz_path.with_suffix(".json")
    if not sidecar.is_file():
        return
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Cannot read cache metadata {sidecar}: {exc}") from exc
    meta["contains_labels"] = False
    meta["contains_prompts"] = False
    tmp = sidecar.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(sidecar)


def sanitize_archive(path: Path, *, verify_only: bool) -> tuple[bool, set[str]]:
    with np.load(path, allow_pickle=False) as archive:
        names = set(archive.files)
        missing = REQUIRED_KEYS - names
        if missing:
            raise ValueError(f"{path} is not a strict TRACE cache; missing {sorted(missing)}")
        present_text = names & TEXT_KEYS
        if not present_text:
            return False, set()
        if verify_only:
            return False, present_text
        payload = {name: np.asarray(archive[name]) for name in archive.files if name not in TEXT_KEYS}

    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as fout:
        np.savez_compressed(fout, **payload)
    tmp.replace(path)
    update_sidecar_metadata(path)
    return True, present_text


def main() -> None:
    args = parse_args()
    root = args.embedding_dir.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Embedding cache directory does not exist: {root}")
    archives = sorted(root.glob("*/train.npz"))
    if not archives:
        raise FileNotFoundError(f"No task train.npz archives found under: {root}")

    changed = 0
    pending = 0
    for path in archives:
        did_change, text_keys = sanitize_archive(path, verify_only=args.verify_only)
        if args.verify_only and text_keys:
            pending += 1
            print(f"[TEXT-CACHE] {path}: contains {sorted(text_keys)}")
        elif did_change:
            changed += 1
            print(f"[SANITIZED] {path}: removed {sorted(text_keys)}")
        else:
            print(f"[CLEAN] {path}")

    if args.verify_only:
        if pending:
            raise SystemExit(
                f"{pending} archive(s) still contain label/prompt text; rerun without --verify_only."
            )
        print(f"[VERIFY] {len(archives)} cache archive(s) contain embeddings only.")
    else:
        print(f"[DONE] sanitized={changed}, clean={len(archives) - changed}, total={len(archives)}")


if __name__ == "__main__":
    main()
