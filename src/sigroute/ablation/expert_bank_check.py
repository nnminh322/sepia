#!/usr/bin/env python3
"""Fail-closed preflight for a frozen T5 LoRA expert bank.

This utility deliberately uses only the Python standard library and the
repository's dependency-free provenance helpers.  It does not load T5, CUDA,
DeepSpeed, or any checkpoint tensor; its job is to catch an absent/incomplete
bank before an expensive conditional-regret cache run starts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sigroute.evaluation.prediction_cache import checkpoint_identity  # noqa: E402
from src.sigroute.ablation.config import ORDERS, normalize_order  # noqa: E402


BANK_PROTOCOL = "t5-frozen-lora-bank-v1"
MIN_CHECKPOINT_BYTES = 256


def saved_weights_dir(run_dir: Path, round_number: int, task: str) -> Path:
    return run_dir / "outputs" / f"{round_number}-{task}" / "saved_weights"


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_expert_bank(
    run_dir: Path,
    tasks: list[str] | tuple[str, ...],
    *,
    order: str | None = None,
) -> dict[str, Any]:
    """Return content provenance, or raise before any model is loaded."""

    run_dir = run_dir.resolve()
    missing: list[str] = []
    sources: list[Path] = []
    identities: list[dict[str, Any]] = []
    for round_number, task in enumerate(tasks, 1):
        saved = saved_weights_dir(run_dir, round_number, task)
        round_errors: list[str] = []
        for filename in ("lora_weights_A.pt", "lora_weights_B.pt"):
            path = saved / filename
            if not path.is_file():
                round_errors.append(f"missing: {path}")
            elif path.stat().st_size < MIN_CHECKPOINT_BYTES:
                round_errors.append(
                    f"placeholder/truncated ({path.stat().st_size} bytes): {path}"
                )
        missing.extend(round_errors)
        if not round_errors:
            sources.append(saved)
            identities.append(checkpoint_identity(saved))

    if missing:
        preview = "\n  ".join(missing[:8])
        remainder = len(missing) - min(len(missing), 8)
        suffix = f"\n  ... and {remainder} more" if remainder else ""
        raise FileNotFoundError(
            f"Frozen LoRA bank is incomplete: {run_dir}\n  {preview}{suffix}\n"
            "Train or restore the complete expert bank before building regret losses; "
            "synthetic fallback is forbidden."
        )

    payload: dict[str, Any] = {
        "protocol": BANK_PROTOCOL,
        "order": order,
        "tasks": list(tasks),
        "expert_checkpoints": identities,
    }
    return {
        **payload,
        "fingerprint": _fingerprint(payload),
        # Source paths are useful for audit but intentionally excluded from the
        # content fingerprint, so moving a byte-identical run does not alter it.
        "run_dir": str(run_dir),
        "sources": sources,
    }


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    return ap


def main() -> None:
    args = parser().parse_args()
    order = normalize_order(args.order)
    try:
        bank = validate_expert_bank(args.run_dir, ORDERS[order], order=order)
    except FileNotFoundError as exc:
        raise SystemExit(f"[expert-bank-preflight] FAILED\n{exc}") from exc
    ready = {
        key: value
        for key, value in bank.items()
        if key not in {"sources", "expert_checkpoints"}
    }
    ready["expert_count"] = len(bank["expert_checkpoints"])
    print("[expert-bank-preflight] PASS: all frozen LoRA experts are real and complete")
    print("[expert-bank-ready] ===== READY-TO-COPY =====")
    print(json.dumps(ready, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
