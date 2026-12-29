"""Stable fingerprints for strict T5 expert-generation caches.

This module intentionally has no torch/transformers dependency so cache provenance
can be tested without loading a model.  Legacy, non-strict cache behavior remains in
``run_t5_sepia.py`` and does not use these helpers.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


CACHE_PROTOCOL = "t5-expert-generation-v1"
LORA_FILES = ("lora_weights_A.pt", "lora_weights_B.pt")
ROUTER_FILES = ("tbdpen_stats.npz", "tbdpen_energy.pt")


def _stable_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_identity(
    saved_weights_dir: str | os.PathLike[str],
    filenames: Iterable[str],
) -> dict[str, Any]:
    """Return a path-independent content identity for selected checkpoint files."""
    root = Path(saved_weights_dir)
    files: dict[str, dict[str, Any]] = {}
    for filename in filenames:
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError(f"Strict provenance needs checkpoint file: {path}")
        files[filename] = {
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    return {"files": files}


def checkpoint_identity(saved_weights_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Return a path-independent content identity for one LoRA expert."""

    return files_identity(saved_weights_dir, LORA_FILES)


def router_checkpoint_identity(saved_weights_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Return a content identity for one saved SigRoute router."""

    return files_identity(saved_weights_dir, ROUTER_FILES)


def examples_identity(examples: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Hash ordered examples; order matters because cached predictions are positional."""

    digest = hashlib.sha256()
    count = 0
    for example in examples:
        digest.update(_stable_json(example))
        digest.update(b"\n")
        count += 1
    return {"count": count, "sha256": digest.hexdigest()}


def value_identity(value: Any) -> dict[str, Any]:
    """Content identity for a JSON-serializable config/tokenizer description."""

    encoded = _stable_json(value)
    return {"bytes": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()}


def build_manifest(
    *,
    task_name: str,
    expert_idx: int,
    expert_checkpoint: Mapping[str, Any],
    examples: Mapping[str, Any],
    model: Mapping[str, Any],
    generation: Mapping[str, Any],
    expert_source: str | None = None,
) -> dict[str, Any]:
    """Build a manifest whose fingerprint excludes the checkpoint's filesystem path."""

    payload = {
        "protocol": CACHE_PROTOCOL,
        "task_name": str(task_name),
        "expert_idx": int(expert_idx),
        "expert_checkpoint": dict(expert_checkpoint),
        "examples": dict(examples),
        "model": dict(model),
        "generation": dict(generation),
    }
    fingerprint = hashlib.sha256(_stable_json(payload)).hexdigest()
    manifest = {**payload, "fingerprint": fingerprint}
    if expert_source is not None:
        # Kept for auditability, but deliberately excluded from the fingerprint so a
        # byte-identical checkpoint remains reusable after moving a run directory.
        manifest["expert_source"] = str(expert_source)
    return manifest


def manifests_match(existing: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return (
        existing.get("protocol") == CACHE_PROTOCOL
        and existing.get("fingerprint") == expected.get("fingerprint")
    )
