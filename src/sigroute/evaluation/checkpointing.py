#!/usr/bin/env python3
"""Minimal TRACE checkpoint and resume helpers.

The checkpoint format intentionally stores only adapter/router state needed for
evaluation and for continuing from the next completed task.  It does not store
optimizer or scheduler state, so an interrupted in-progress task is restarted
from the latest completed task.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ADAPTER_STATE_FILE = "adapter_state.pt"
MANIFEST_FILE = "checkpoint_manifest.json"
LORA_A_FILE = "lora_weights_A.pt"
LORA_B_FILE = "lora_weights_B.pt"
ROUTER_DIR = "sepia_router"


def _import_torch():
    import torch

    return torch


def current_lora_state_dict_A(model) -> dict[str, Any]:
    return {
        k: v.detach().clone().cpu()
        for k, v in model.named_parameters()
        if "lora_A" in k and "previous_lora_weights" not in k
    }


def current_lora_state_dict_B(model) -> dict[str, Any]:
    return {
        k: v.detach().clone().cpu()
        for k, v in model.named_parameters()
        if "lora_B" in k and "previous_lora_weights" not in k
    }


def current_adapter_state_dict(model) -> dict[str, Any]:
    """Return trainable current-task adapter state, excluding past adapters."""
    state: dict[str, Any] = {}
    for name, param in model.named_parameters():
        is_current_lora = "lora" in name and "previous_lora_weights" not in name
        is_current_trans = "trans_input" in name and "previous_trans_input" not in name
        is_prompt_key = "prompt_key" in name and "previous_prompts_keys" not in name
        if is_current_lora or is_current_trans or is_prompt_key:
            state[name] = param.detach().clone().cpu()
    return state


def load_named_parameter_state(model, state: dict[str, Any], strict: bool = False) -> dict[str, Any]:
    """Copy a flat named-parameter state into an already-created model."""
    torch = _import_torch()
    named_params = dict(model.named_parameters())
    loaded: list[str] = []
    missing: list[str] = []
    unexpected: list[str] = []

    for name, tensor in state.items():
        if name not in named_params:
            unexpected.append(name)
            continue
        param = named_params[name]
        if tuple(param.shape) != tuple(tensor.shape):
            unexpected.append(name)
            continue
        with torch.no_grad():
            param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
        loaded.append(name)

    if strict:
        for name in named_params:
            is_current_lora = "lora" in name and "previous_lora_weights" not in name
            is_current_trans = "trans_input" in name and "previous_trans_input" not in name
            is_prompt_key = "prompt_key" in name and "previous_prompts_keys" not in name
            if (is_current_lora or is_current_trans or is_prompt_key) and name not in state:
                missing.append(name)
        if missing or unexpected:
            raise RuntimeError(
                f"Adapter state mismatch: missing={len(missing)}, unexpected={len(unexpected)}"
            )

    return {"loaded": loaded, "missing": missing, "unexpected": unexpected}


def save_minimal_adapter_checkpoint(model, checkpoint_dir: str | Path, manifest: dict[str, Any]) -> None:
    """Save current adapter state plus legacy LoRA files for backward compatibility."""
    torch = _import_torch()
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(current_lora_state_dict_A(model), checkpoint_dir / LORA_A_FILE)
    torch.save(current_lora_state_dict_B(model), checkpoint_dir / LORA_B_FILE)
    torch.save(current_adapter_state_dict(model), checkpoint_dir / ADAPTER_STATE_FILE)
    write_manifest(checkpoint_dir, manifest)


def load_minimal_adapter_checkpoint(model, checkpoint_dir: str | Path) -> dict[str, Any]:
    """Load adapter_state.pt when present; otherwise fall back to legacy LoRA files."""
    torch = _import_torch()
    checkpoint_dir = Path(checkpoint_dir)
    adapter_path = checkpoint_dir / ADAPTER_STATE_FILE
    if adapter_path.exists():
        try:
            state = torch.load(adapter_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(adapter_path, map_location="cpu")
        info = load_named_parameter_state(model, state, strict=False)
        info["format"] = ADAPTER_STATE_FILE
        return info

    lora_a_path = checkpoint_dir / LORA_A_FILE
    lora_b_path = checkpoint_dir / LORA_B_FILE
    if not lora_a_path.exists() or not lora_b_path.exists():
        raise FileNotFoundError(
            f"Missing adapter checkpoint in {checkpoint_dir}; expected {ADAPTER_STATE_FILE} "
            f"or both {LORA_A_FILE} and {LORA_B_FILE}"
        )
    try:
        state_a = torch.load(lora_a_path, map_location="cpu", weights_only=True)
        state_b = torch.load(lora_b_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_a = torch.load(lora_a_path, map_location="cpu")
        state_b = torch.load(lora_b_path, map_location="cpu")
    state = {}
    state.update(state_a)
    state.update(state_b)
    info = load_named_parameter_state(model, state, strict=False)
    info["format"] = "legacy_lora"
    return info


def write_manifest(checkpoint_dir: str | Path, manifest: dict[str, Any]) -> None:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_dir / f"{MANIFEST_FILE}.tmp"
    with tmp_path.open("w", encoding="utf-8") as fout:
        json.dump(manifest, fout, ensure_ascii=False, indent=2, sort_keys=True)
    tmp_path.replace(checkpoint_dir / MANIFEST_FILE)


def _file_complete(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _router_files_complete(router_dir: Path, router_type: str = "tbdpen") -> bool:
    if not router_dir.is_dir():
        return False
    router_type = router_type.lower()
    if router_type == "tbdpen":
        return _file_complete(router_dir / "tbdpen_stats.npz") and _file_complete(
            router_dir / "tbdpen_energy.pt"
        )
    if router_type == "sepia":
        return (
            _file_complete(router_dir / "sepia_stats.npz")
            and _file_complete(router_dir / "residual_scorer.pt")
            and _file_complete(router_dir / "reliability_gate.pt")
        )
    return any(router_dir.iterdir())


def checkpoint_complete(
    checkpoint_dir: str | Path,
    router_type: str = "tbdpen",
    require_router: bool = True,
) -> bool:
    checkpoint_dir = Path(checkpoint_dir)
    has_adapter = (
        _file_complete(checkpoint_dir / ADAPTER_STATE_FILE)
        or (_file_complete(checkpoint_dir / LORA_A_FILE) and _file_complete(checkpoint_dir / LORA_B_FILE))
    )
    has_router = (
        _router_files_complete(checkpoint_dir / ROUTER_DIR, router_type=router_type)
        if require_router
        else True
    )
    return checkpoint_dir.is_dir() and has_adapter and has_router


def causal_protocol_issues(
    checkpoint_dir: str | Path,
    *,
    router_type: str,
    arrival_prefix: list[str],
    dr_enabled: bool,
    dr_eta: float,
    dr_tau_g: float,
    dr_kappa_floor: float,
    causal_run_contract: str | None = None,
) -> list[str]:
    """Return strict-causal compatibility failures for a resumable checkpoint.

    A complete adapter/router directory is not sufficient for a paper SigRoute
    rerun: legacy TRACE artifacts may have been trained using global geometry.
    This validator makes the causal provenance recorded in the manifest part of
    the resume contract.
    """
    checkpoint_dir = Path(checkpoint_dir)
    issues: list[str] = []
    if not checkpoint_complete(checkpoint_dir, router_type=router_type):
        return ["adapter or router files are incomplete"]

    manifest_path = checkpoint_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        return [f"missing {MANIFEST_FILE}"]
    try:
        with manifest_path.open("r", encoding="utf-8") as fin:
            manifest = json.load(fin)
    except Exception as exc:
        return [f"cannot read {MANIFEST_FILE}: {exc}"]

    protocol = manifest.get("causal_signature_protocol")
    if not isinstance(protocol, dict):
        return ["missing causal_signature_protocol manifest entry"]
    if protocol.get("enabled") is not True:
        issues.append("causal_signature_protocol.enabled is not true")
    actual_prefix = [str(task) for task in protocol.get("arrival_prefix", [])]
    if actual_prefix != [str(task) for task in arrival_prefix]:
        issues.append(
            "arrival_prefix mismatch: "
            f"expected {arrival_prefix!r}, found {actual_prefix!r}"
        )
    if protocol.get("old_embedding_cache_reads") is not False:
        issues.append("old_embedding_cache_reads is not recorded as false")
    if causal_run_contract is not None:
        actual_contract = protocol.get("run_contract")
        if actual_contract != causal_run_contract:
            issues.append(
                "run_contract mismatch: "
                f"expected {causal_run_contract!r}, found {actual_contract!r}"
            )
    cache_access = protocol.get("current_embedding_cache")
    if not isinstance(cache_access, dict):
        issues.append("missing current_embedding_cache manifest entry")
    else:
        if cache_access.get("current_task_only") is not True:
            issues.append("current_embedding_cache.current_task_only is not true")
        if cache_access.get("future_cache_entries_read") is not False:
            issues.append("current_embedding_cache.future_cache_entries_read is not false")

    actual_dr = protocol.get("directed_reclaimability")
    if not isinstance(actual_dr, dict):
        issues.append("missing directed_reclaimability manifest entry")
        return issues
    if bool(actual_dr.get("enabled", False)) != bool(dr_enabled):
        issues.append(
            "directed_reclaimability.enabled mismatch: "
            f"expected {bool(dr_enabled)!r}, found {actual_dr.get('enabled')!r}"
        )
    for key, expected in (
        ("eta", dr_eta),
        ("tau_g", dr_tau_g),
        ("kappa_floor", dr_kappa_floor),
    ):
        try:
            actual = float(actual_dr[key])
        except (KeyError, TypeError, ValueError):
            issues.append(f"directed_reclaimability.{key} is missing or invalid")
            continue
        if not math.isclose(actual, float(expected), rel_tol=1e-12, abs_tol=1e-12):
            issues.append(
                f"directed_reclaimability.{key} mismatch: "
                f"expected {expected!r}, found {actual!r}"
            )
    return issues


def causal_protocol_complete(
    checkpoint_dir: str | Path,
    **kwargs: Any,
) -> bool:
    return not causal_protocol_issues(checkpoint_dir, **kwargs)


def prediction_file_complete(path: str | Path) -> bool:
    path = Path(path)
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with path.open("r", encoding="utf-8") as fin:
            data = json.load(fin)
    except Exception:
        return False
    predictions = data.get("results", data.get("predictions", []))
    labels = data.get("labels", data.get("ground_truths", []))
    if not isinstance(predictions, list) or not isinstance(labels, list):
        return False
    return len(predictions) > 0 and len(predictions) == len(labels)


def round_predictions_complete(
    prediction_dir: str | Path,
    task_order: list[str],
    round_id: int,
) -> bool:
    prediction_dir = Path(prediction_dir)
    if round_id < 0 or round_id >= len(task_order):
        return False
    for task_idx, task_name in enumerate(task_order[: round_id + 1]):
        path = prediction_dir / f"results-{round_id}-{task_idx}-{task_name}.json"
        if not prediction_file_complete(path):
            return False
    return True


def checkpoint_path_for(outputs_dir: str | Path, task_order: list[str], task_id: int) -> Path:
    return Path(outputs_dir) / f"{task_id + 1}-{task_order[task_id]}" / "saved_weights"


def contiguous_completed_checkpoints(
    outputs_dir: str | Path,
    task_order: list[str],
    router_type: str = "tbdpen",
) -> int:
    count = 0
    for task_id in range(len(task_order)):
        if checkpoint_complete(checkpoint_path_for(outputs_dir, task_order, task_id), router_type):
            count += 1
        else:
            break
    return count


def scan_progress(
    outputs_dir: str | Path,
    prediction_dir: str | Path,
    task_order: list[str],
    router_type: str = "tbdpen",
) -> dict[str, Any]:
    checkpoint_status = []
    prediction_status = []
    completed = contiguous_completed_checkpoints(outputs_dir, task_order, router_type)
    for task_id, task_name in enumerate(task_order):
        ckpt = checkpoint_path_for(outputs_dir, task_order, task_id)
        checkpoint_status.append(
            {
                "task_id": task_id,
                "task_name": task_name,
                "checkpoint_dir": str(ckpt),
                "checkpoint_complete": checkpoint_complete(ckpt, router_type),
            }
        )
        prediction_status.append(
            {
                "round": task_id,
                "complete": round_predictions_complete(prediction_dir, task_order, task_id),
            }
        )
    first_pending_eval = -1
    for task_id in range(completed):
        if not prediction_status[task_id]["complete"]:
            first_pending_eval = task_id
            break
    return {
        "completed_checkpoints": completed,
        "first_pending_eval_round": first_pending_eval,
        "next_train_task": completed,
        "checkpoint_status": checkpoint_status,
        "prediction_status": prediction_status,
    }


def _parse_task_order(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _cmd_checkpoint_complete(args: argparse.Namespace) -> int:
    return 0 if checkpoint_complete(args.path, args.router_type, require_router=args.require_router) else 1


def _cmd_causal_checkpoint_complete(args: argparse.Namespace) -> int:
    issues = causal_protocol_issues(
        args.path,
        router_type=args.router_type,
        arrival_prefix=_parse_task_order(args.arrival_prefix),
        dr_enabled=bool(args.dr_enabled),
        dr_eta=args.dr_eta,
        dr_tau_g=args.dr_tau_g,
        dr_kappa_floor=args.dr_kappa_floor,
        causal_run_contract=args.causal_run_contract,
    )
    if not issues:
        return 0
    for issue in issues:
        print(f"[CAUSAL-CHECKPOINT] {issue}")
    return 1


def _cmd_round_complete(args: argparse.Namespace) -> int:
    return 0 if round_predictions_complete(args.prediction_dir, _parse_task_order(args.task_order), args.round) else 1


def _cmd_prediction_complete(args: argparse.Namespace) -> int:
    return 0 if prediction_file_complete(args.path) else 1


def _cmd_scan(args: argparse.Namespace) -> int:
    info = scan_progress(
        args.outputs_dir,
        args.prediction_dir,
        _parse_task_order(args.task_order),
        args.router_type,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TRACE checkpoint/resume helpers")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ckpt = sub.add_parser("checkpoint-complete")
    p_ckpt.add_argument("--path", required=True)
    p_ckpt.add_argument("--router_type", default="tbdpen")
    p_ckpt.add_argument("--adapter_only", dest="require_router", action="store_false")
    p_ckpt.set_defaults(require_router=True)
    p_ckpt.set_defaults(func=_cmd_checkpoint_complete)

    p_causal_ckpt = sub.add_parser("causal-checkpoint-complete")
    p_causal_ckpt.add_argument("--path", required=True)
    p_causal_ckpt.add_argument("--router_type", default="tbdpen")
    p_causal_ckpt.add_argument("--arrival_prefix", required=True)
    p_causal_ckpt.add_argument("--dr_enabled", type=int, choices=(0, 1), required=True)
    p_causal_ckpt.add_argument("--dr_eta", type=float, required=True)
    p_causal_ckpt.add_argument("--dr_tau_g", type=float, required=True)
    p_causal_ckpt.add_argument("--dr_kappa_floor", type=float, required=True)
    p_causal_ckpt.add_argument("--causal_run_contract", default=None)
    p_causal_ckpt.set_defaults(func=_cmd_causal_checkpoint_complete)

    p_round = sub.add_parser("round-complete")
    p_round.add_argument("--prediction_dir", required=True)
    p_round.add_argument("--task_order", required=True)
    p_round.add_argument("--round", type=int, required=True)
    p_round.set_defaults(func=_cmd_round_complete)

    p_pred = sub.add_parser("prediction-complete")
    p_pred.add_argument("--path", required=True)
    p_pred.set_defaults(func=_cmd_prediction_complete)

    p_scan = sub.add_parser("scan")
    p_scan.add_argument("--outputs_dir", required=True)
    p_scan.add_argument("--prediction_dir", required=True)
    p_scan.add_argument("--task_order", required=True)
    p_scan.add_argument("--router_type", default="tbdpen")
    p_scan.set_defaults(func=_cmd_scan)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
