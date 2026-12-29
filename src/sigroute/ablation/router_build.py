#!/usr/bin/env python3
"""Build causal-prefix T5 router checkpoints without training T5 experts.

This is the router-side half of the crossed ablation design. It intentionally
matches the T5 trainer's data protocol: fit each task signature from the complete
cached train split, then fit the residual with only the first 500 embeddings. A
fresh router object is created for every prefix and the preceding checkpoint is
loaded, mirroring the one-process-per-task T5 shell runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sigroute.router.router import TBDPENRouter  # noqa: E402
from src.sigroute.evaluation.prediction_cache import (  # noqa: E402
    router_checkpoint_identity as checkpoint_identity,
)
from src.sigroute.ablation.config import (  # noqa: E402
    ROUTER_PRESETS,
    ROUTER_CONTROL_ROWS,
    ORDERS,
    REGRET_CACHE_PROTOCOL,
    RouterPreset,
    normalize_order,
)


PROTOCOL = "t5_ablation_router_v4"
MANIFEST_NAME = "ablation_router_manifest.json"


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_embeddings(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing T5 train embedding cache: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "embeddings" not in data.files:
            raise ValueError(f"Embedding cache has no 'embeddings' array: {path}")
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError(f"Expected non-empty rank-2 embeddings in {path}, got {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"Non-finite values found in embedding cache: {path}")
    return embeddings


def _make_router(d: int, preset: RouterPreset, device: str) -> TBDPENRouter:
    return TBDPENRouter(
        d=d,
        K=preset.K,
        shrinkage=preset.shrinkage,
        til_degradation=preset.til_degradation,
        topology_k=preset.topology_k,
        boundary_thresh=preset.boundary_thresh,
        residual_hidden=preset.residual_hidden,
        residual_lr=preset.residual_lr,
        residual_epochs=preset.residual_epochs,
        eta_boundary=preset.eta_boundary,
        n_confident=preset.n_confident,
        n_boundary=preset.n_boundary,
        score_dist=preset.score_dist,
        router_mode=preset.router_mode,
        deterministic_inference=True,
        partition_mode=preset.partition_mode,
        partition_seed=preset.partition_seed,
        tilt_objective=preset.tilt_objective,
        tilt_lr=preset.tilt_lr,
        tilt_epochs=preset.tilt_epochs,
        tilt_tau=preset.tilt_tau,
        tilt_lambda=preset.tilt_lambda,
        tilt_weight_decay=preset.tilt_weight_decay,
        device=device,
    )


def _resolved_preset(args: argparse.Namespace) -> RouterPreset:
    preset = ROUTER_PRESETS[args.variant]
    updates: dict[str, Any] = {}
    for arg_name, field_name in (
        ("residual_epochs", "residual_epochs"),
        ("residual_lr", "residual_lr"),
        ("n_confident", "n_confident"),
        ("n_boundary", "n_boundary"),
        ("partition_seed", "partition_seed"),
        ("tilt_lr", "tilt_lr"),
        ("tilt_epochs", "tilt_epochs"),
        ("tilt_tau", "tilt_tau"),
        ("tilt_lambda", "tilt_lambda"),
        ("stability_samples_per_task", "stability_samples_per_task"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            updates[field_name] = value
    return replace(preset, **updates) if updates else preset


def _fingerprint_payload(
    *,
    preset: RouterPreset,
    order: str,
    task_order: list[str],
    seed: int,
    signature_max_samples: int,
    residual_max_samples: int,
    device: str,
    embedding_dir: Path,
    bootstrap_run_dir: Path | None,
    regret_cache_dir: Path | None,
    regret_loss_key: str,
    signature_fraction: float | None = None,
) -> dict[str, Any]:
    payload = {
        "protocol": PROTOCOL,
        "order": order,
        "task_order": task_order,
        "seed": int(seed),
        "signature_max_samples": int(signature_max_samples),
        "residual_max_samples": int(residual_max_samples),
        "device": device,
        "embedding_dir": str(embedding_dir.resolve()),
        "bootstrap_run_dir": (
            str(bootstrap_run_dir.resolve()) if bootstrap_run_dir is not None else None
        ),
        "regret_cache_dir": (
            str(regret_cache_dir.resolve()) if regret_cache_dir is not None else None
        ),
        "regret_loss_key": regret_loss_key,
        "router": asdict(preset),
        "dr_enabled": False,
    }
    if signature_fraction is not None:
        payload["signature_fraction"] = float(signature_fraction)
    return payload


def _fingerprint(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _round_dir(run_dir: Path, round_number: int, task: str) -> Path:
    return run_dir / "outputs" / f"{round_number}-{task}" / "saved_weights"


def _checkpoint_complete(path: Path) -> bool:
    return (path / "tbdpen_stats.npz").is_file() and (path / "tbdpen_energy.pt").is_file()


def _load_round_manifest(path: Path) -> dict[str, Any] | None:
    manifest = path / MANIFEST_NAME
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text(encoding="utf-8"))


def _router_checkpoint_identity(path: Path) -> dict[str, Any]:
    try:
        return checkpoint_identity(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Incomplete router checkpoint {path}: {exc}") from exc


def _apply_runtime_preset(router: TBDPENRouter, preset: RouterPreset) -> None:
    """Reapply fields intentionally changed by a branch after loading Full."""

    # K, til_degradation and shrinkage are restored from the bootstrap checkpoint
    # by TBDPENRouter.load(), so a preset that varies them (the statistical_k*
    # ladder) silently ran at the bootstrap's K from round 2 onward and produced a
    # flat sweep. They belong in the reapply set for the same reason every field
    # below does.
    router.K = preset.K
    router.til_degradation = preset.til_degradation
    router.shrinkage = preset.shrinkage
    router.score_dist = preset.score_dist
    router.router_mode = preset.router_mode
    router.residual_scale = 1.0 if preset.router_mode in {"residual", "full"} else 0.0
    router.tilt_objective = preset.tilt_objective
    router.tilt_lr = preset.tilt_lr
    router.tilt_epochs = preset.tilt_epochs
    router.tilt_tau = preset.tilt_tau
    router.tilt_lambda = preset.tilt_lambda
    router.tilt_weight_decay = preset.tilt_weight_decay
    router.topology_k = preset.topology_k
    router.n_confident = preset.n_confident
    router.n_boundary = preset.n_boundary
    router.eta_boundary = preset.eta_boundary
    router.deterministic_inference = True
    router.partition_mode = preset.partition_mode
    router.partition_seed = preset.partition_seed
    router._rebuild_graph()


def _load_regret_cache(
    cache_dir: Path,
    order: str,
    round_number: int,
    task: str,
    expected_tasks: list[str],
    loss_key: str,
) -> tuple[np.ndarray, dict[str, Any], Path]:
    path = cache_dir / f"{round_number:02d}-{task}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing held-out regret cache: {path}. Run cache_t5_regret_losses.py first."
        )
    with np.load(path, allow_pickle=False) as data:
        if loss_key not in data.files:
            raise ValueError(f"Regret cache {path} has no {loss_key!r}; keys={data.files}")
        losses = np.asarray(data[loss_key], dtype=np.float32)
        task_ids = [str(value) for value in np.asarray(data["expert_task_ids"]).tolist()]
        split = str(np.asarray(data["split"]).item())
        source_task = str(np.asarray(data["source_task"]).item())
        example_indices = np.asarray(data["example_indices"], dtype=np.int64)
    if split != "dev":
        raise ValueError(f"Regret cache must use held-out dev, got {split!r}: {path}")
    if task_ids != expected_tasks:
        raise ValueError(f"Regret cache prefix mismatch in {path}: {task_ids} != {expected_tasks}")
    if source_task != task:
        raise ValueError(f"Regret cache source task mismatch in {path}: {source_task!r} != {task!r}")
    if losses.ndim != 2 or losses.shape[1] != len(expected_tasks):
        raise ValueError(f"Invalid regret loss shape in {path}: {losses.shape}")
    if len(example_indices) != len(losses) or not np.array_equal(
        example_indices, np.arange(len(losses), dtype=np.int64)
    ):
        raise ValueError(f"Regret cache examples are not the deterministic dev prefix: {path}")
    if not np.isfinite(losses).all():
        raise ValueError(f"Regret cache contains NaN/Inf: {path}")
    manifest_path = path.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing regret cache manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = manifest.get("fingerprint")
    if not isinstance(fingerprint, str) or fingerprint.startswith("autogen_"):
        raise ValueError(
            f"Synthetic/unverifiable regret cache is forbidden: {manifest_path}"
        )
    if manifest.get("protocol") != REGRET_CACHE_PROTOCOL:
        raise ValueError(
            f"Regret cache protocol mismatch in {manifest_path}: "
            f"{manifest.get('protocol')!r} != {REGRET_CACHE_PROTOCOL!r}"
        )
    unsigned = {key: value for key, value in manifest.items() if key != "fingerprint"}
    if _fingerprint(unsigned) != fingerprint:
        raise ValueError(f"Regret cache manifest fingerprint is invalid: {manifest_path}")
    expected_fields = {
        "order": order,
        "round": round_number,
        "task": task,
        "task_prefix": expected_tasks,
        "split": "dev",
        "n_examples": len(losses),
    }
    mismatched = {
        key: (manifest.get(key), value)
        for key, value in expected_fields.items()
        if manifest.get(key) != value
    }
    if mismatched:
        raise ValueError(
            f"Regret cache manifest mismatch in {manifest_path}: {mismatched}"
        )
    example_identity = manifest.get("examples")
    if not isinstance(example_identity, dict) or example_identity.get("count") != len(losses):
        raise ValueError(f"Regret cache has no valid ordered-example identity: {manifest_path}")
    checkpoints = manifest.get("expert_checkpoints")
    if not isinstance(checkpoints, list) or len(checkpoints) != len(expected_tasks):
        raise ValueError(f"Regret cache has no complete expert provenance: {manifest_path}")
    for checkpoint in checkpoints:
        files = checkpoint.get("files") if isinstance(checkpoint, dict) else None
        if not isinstance(files, dict) or set(files) != {
            "lora_weights_A.pt", "lora_weights_B.pt"
        }:
            raise ValueError(f"Invalid LoRA checkpoint provenance: {manifest_path}")
        for identity in files.values():
            if (
                not isinstance(identity, dict)
                or int(identity.get("bytes", 0)) < 256
                or not isinstance(identity.get("sha256"), str)
                or len(identity["sha256"]) != 64
            ):
                raise ValueError(f"Invalid LoRA checkpoint identity: {manifest_path}")
    if loss_key == "decoded_losses" and ((losses < 0).any() or (losses > 1).any()):
        raise ValueError(f"Decoded regret losses must lie in [0, 1]: {path}")
    return losses, manifest, path


def build(args: argparse.Namespace) -> None:
    order = normalize_order(args.order)
    task_order = _csv(args.task_order) if args.task_order else list(ORDERS[order])
    if not task_order:
        raise ValueError("Empty task order")
    if args.signature_fraction is not None and not (0.0 < args.signature_fraction <= 1.0):
        raise ValueError(
            f"--signature-fraction must satisfy 0<f<=1, got {args.signature_fraction!r}"
        )
    if args.bootstrap_run_dir is not None and args.variant in ROUTER_CONTROL_ROWS:
        raise ValueError(
            f"Clean router control {args.variant!r} must be built independently; "
            "do not pass --bootstrap-run-dir"
        )
    preset = _resolved_preset(args)
    if preset.router_mode == "tilt" and args.regret_cache_dir is None:
        raise ValueError(f"Router variant {args.variant!r} requires --regret-cache-dir")
    if preset.router_mode != "tilt" and args.regret_cache_dir is not None:
        raise ValueError("--regret-cache-dir is only valid for the replacement tilt-router rows")
    base_payload = _fingerprint_payload(
        preset=preset,
        order=order,
        task_order=task_order,
        seed=args.seed,
        signature_max_samples=args.signature_max_samples,
        residual_max_samples=args.residual_max_samples,
        device=args.device,
        embedding_dir=args.embedding_dir,
        bootstrap_run_dir=args.bootstrap_run_dir,
        regret_cache_dir=args.regret_cache_dir,
        regret_loss_key=args.regret_loss_key,
        signature_fraction=args.signature_fraction,
    )
    config_hash = _fingerprint(base_payload)

    plan = {
        **base_payload,
        "config_sha256": config_hash,
        "run_dir": str(args.run_dir.resolve()),
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if args.dry_run:
        for idx, task in enumerate(task_order, 1):
            print(
                f"[DRY-RUN] round={idx:02d} task={task} "
                f"train={args.embedding_dir / task / 'train.npz'} "
                f"save={_round_dir(args.run_dir, idx, task)} "
                f"bootstrap={(_round_dir(args.bootstrap_run_dir, idx, task) if args.bootstrap_run_dir and idx == 1 else '-')}"
            )
        return

    args.run_dir.mkdir(parents=True, exist_ok=True)
    root_manifest = args.run_dir / "ablation_router_plan.json"
    if root_manifest.exists() and not args.overwrite:
        existing = json.loads(root_manifest.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != config_hash:
            raise RuntimeError(
                f"Router run directory already belongs to a different configuration: {args.run_dir}. "
                "Use a new run name or pass --overwrite explicitly."
            )
    root_manifest.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    previous_dir: Path | None = None
    dimension: int | None = None
    bootstrap_reference = (
        _round_dir(args.bootstrap_run_dir, 1, task_order[0])
        if args.bootstrap_run_dir is not None else None
    )
    bootstrap_reference_identity = (
        _router_checkpoint_identity(bootstrap_reference)
        if bootstrap_reference is not None else None
    )
    for round_number, task in enumerate(task_order, 1):
        out_dir = _round_dir(args.run_dir, round_number, task)
        embedding_path = args.embedding_dir / task / "train.npz"
        embedding_hash = _sha256(embedding_path)
        dev_embedding_path = args.embedding_dir / task / "dev.npz"
        dev_embedding_hash = (
            _sha256(dev_embedding_path) if preset.router_mode == "tilt" else None
        )
        regret_cache_path = (
            args.regret_cache_dir / f"{round_number:02d}-{task}.npz"
            if args.regret_cache_dir is not None else None
        )
        regret_cache_hash = (
            _sha256(regret_cache_path) if regret_cache_path is not None else None
        )
        bootstrap_dir = (
            bootstrap_reference
            if bootstrap_reference is not None and round_number == 1
            else None
        )
        bootstrap_identity = bootstrap_reference_identity
        existing = _load_round_manifest(out_dir)
        if _checkpoint_complete(out_dir) and not args.overwrite:
            if existing is None or existing.get("config_sha256") != config_hash:
                raise RuntimeError(
                    f"Existing router checkpoint is not provenance-compatible: {out_dir}. "
                    "Use a new run name or pass --overwrite explicitly."
                )
            expected_prefix = task_order[:round_number]
            if existing.get("task_prefix") != expected_prefix:
                raise RuntimeError(f"Existing router prefix mismatch in {out_dir}")
            if existing.get("embedding_sha256") != embedding_hash:
                raise RuntimeError(
                    f"Embedding cache changed since router checkpoint was built: {embedding_path}"
                )
            if existing.get("dev_embedding_sha256") != dev_embedding_hash:
                raise RuntimeError(f"Dev embedding cache changed since {out_dir} was built")
            if existing.get("regret_cache_sha256") != regret_cache_hash:
                raise RuntimeError(f"Regret cache changed since {out_dir} was built")
            if existing.get("bootstrap_identity") != bootstrap_identity:
                raise RuntimeError(f"Bootstrap router changed since {out_dir} was built")
            if existing.get("artifact_identity") != _router_checkpoint_identity(out_dir):
                raise RuntimeError(f"Router checkpoint content changed after build: {out_dir}")
            print(f"[router-ablation] round {round_number}/{len(task_order)} {task}: compatible checkpoint, skip")
            previous_dir = out_dir
            dimension = int(existing["embedding_dim"])
            continue
        if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
            raise RuntimeError(
                f"Incomplete router checkpoint directory exists: {out_dir}. "
                "Inspect it, then use a new run name or --overwrite."
            )

        embeddings = _load_embeddings(embedding_path)
        if dimension is None:
            dimension = int(embeddings.shape[1])
        elif embeddings.shape[1] != dimension:
            raise ValueError(
                f"Embedding dimension changed at task {task}: {embeddings.shape[1]} != {dimension}"
            )

        signature_embeddings = embeddings
        if args.signature_fraction is not None:
            frac_n = max(1, math.ceil(args.signature_fraction * len(embeddings)))
            signature_embeddings = embeddings[:frac_n]
        elif args.signature_max_samples > 0:
            signature_embeddings = signature_embeddings[: args.signature_max_samples]
        residual_embeddings = signature_embeddings
        if args.residual_max_samples > 0:
            residual_embeddings = residual_embeddings[: args.residual_max_samples]

        # Isolate router initialization/training from caller RNG state. Full and
        # every residual branch use seed+round, so stochastic pseudo-cores and
        # Dropout are paired until the ablated objective makes them diverge.
        round_seed = args.seed + round_number - 1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(round_seed)
            router = _make_router(d=dimension, preset=preset, device=args.device)
            router.rng = np.random.default_rng(round_seed)
            if bootstrap_dir is not None:
                router.load(str(bootstrap_dir))
                if (
                    router.K != preset.K
                    or router.shrinkage != preset.shrinkage
                    or router.partition_mode != preset.partition_mode
                    or router.partition_seed != preset.partition_seed
                ):
                    raise RuntimeError(
                        "Bootstrap signature family is incompatible with the branch: "
                        f"K={router.K}/{preset.K}, shrinkage={router.shrinkage}/{preset.shrinkage}, "
                        f"partition={router.partition_mode}/{preset.partition_mode}, "
                        f"partition_seed={router.partition_seed}/{preset.partition_seed}"
                    )
                _apply_runtime_preset(router, preset)
                loaded = [str(item) for item in router.signatures]
                if loaded != [task]:
                    raise RuntimeError(
                        f"Round-1 bootstrap must contain only {task!r}, found {loaded}"
                    )
                fitted_n = sum(comp.n for comp in router.signatures[task].components)
                if fitted_n != len(signature_embeddings):
                    raise RuntimeError(
                        f"Bootstrap signature sample count {fitted_n} != cache count "
                        f"{len(signature_embeddings)} for {task}"
                    )
                residual_metrics = {"bootstrapped_from_full_round1": 1.0}
            elif previous_dir is not None:
                router.load(str(previous_dir))
                _apply_runtime_preset(router, preset)

            if bootstrap_dir is None:
                expected_old = task_order[: round_number - 1]
                loaded = [str(item) for item in router.signatures]
                if loaded != expected_old:
                    raise RuntimeError(
                        f"Causal router mismatch before {task}: expected {expected_old}, loaded {loaded}"
                    )
                router.add_task(task_id=task, h_train=signature_embeddings)
                actual = [str(item) for item in router.signatures]
                expected = task_order[:round_number]
                if actual != expected:
                    raise RuntimeError(f"Causal router mismatch after {task}: expected {expected}, got {actual}")
                residual_metrics = {}
                if preset.router_mode == "tilt":
                    dev_embeddings = _load_embeddings(dev_embedding_path)
                    losses, regret_manifest, loaded_regret_path = _load_regret_cache(
                        args.regret_cache_dir,
                        order,
                        round_number,
                        task,
                        task_order[:round_number],
                        args.regret_loss_key,
                    )
                    if len(losses) > len(dev_embeddings):
                        raise ValueError(
                            f"Regret cache has {len(losses)} rows but dev embeddings have "
                            f"{len(dev_embeddings)} for {task}"
                        )
                    dev_embeddings = dev_embeddings[: len(losses)]
                    router.train()
                    torch.manual_seed(round_seed)
                    router.rng = np.random.default_rng(round_seed)
                    residual_metrics = router.optimize_tilt(
                        h_current=dev_embeddings,
                        loss_matrix=losses,
                        current_task_id=task,
                        stability_samples_per_task=preset.stability_samples_per_task,
                    )
                    residual_metrics["regret_cache"] = str(loaded_regret_path.resolve())
                    residual_metrics["regret_cache_manifest_fingerprint"] = regret_manifest.get(
                        "fingerprint"
                    )
                elif preset.router_mode != "score":
                    router.train()
                    torch.manual_seed(round_seed)
                    router.rng = np.random.default_rng(round_seed)
                    residual_metrics = router.optimize_residual(
                        h_current=residual_embeddings,
                        current_task_id=task,
                    )

        out_dir.mkdir(parents=True, exist_ok=True)
        router.save(str(out_dir))
        if preset.router_mode == "tilt":
            (out_dir / "ocrg_diagnostics.json").write_text(
                json.dumps(residual_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        artifact_identity = _router_checkpoint_identity(out_dir)
        round_manifest = {
            **base_payload,
            "config_sha256": config_hash,
            "round": round_number,
            "task": task,
            "task_prefix": task_order[:round_number],
            "embedding_path": str(embedding_path.resolve()),
            "embedding_sha256": embedding_hash,
            "dev_embedding_path": (
                str(dev_embedding_path.resolve()) if preset.router_mode == "tilt" else None
            ),
            "dev_embedding_sha256": dev_embedding_hash,
            "regret_cache_path": (
                str(regret_cache_path.resolve()) if regret_cache_path is not None else None
            ),
            "regret_cache_sha256": regret_cache_hash,
            "embedding_dim": dimension,
            "signature_samples": int(len(signature_embeddings)),
            "residual_samples": int(len(residual_embeddings)),
            "residual_metrics": residual_metrics,
            "bootstrap_path": (
                str(bootstrap_reference.resolve()) if bootstrap_reference is not None else None
            ),
            "bootstrap_identity": bootstrap_identity,
            "artifact_identity": artifact_identity,
        }
        (out_dir / MANIFEST_NAME).write_text(
            json.dumps(round_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / ".router_done").touch()
        print(
            f"[router-ablation] round {round_number}/{len(task_order)} {task}: "
            f"signature_n={len(signature_embeddings)} residual_n={len(residual_embeddings)} -> {out_dir}"
        )
        previous_dir = out_dir


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--order",
        required=True,
        help="superni_order1/2 or long_order3/4",
    )
    ap.add_argument("--task-order", default=None, help="optional comma-separated override (tests only)")
    ap.add_argument("--variant", required=True, choices=sorted(ROUTER_PRESETS))
    ap.add_argument("--embedding-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument(
        "--regret-cache-dir",
        type=Path,
        default=None,
        help="held-out expert-loss cache required by proper-logistic/O-CRG rows",
    )
    ap.add_argument(
        "--regret-loss-key",
        choices=("decoded_losses", "nll_losses"),
        default="decoded_losses",
    )
    ap.add_argument(
        "--bootstrap-run-dir",
        type=Path,
        default=None,
        help="legacy Gaussian/no-topology round-1 source; clean controls reject it",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--signature-max-samples", type=int, default=0, help="0 uses the complete train cache")
    ap.add_argument(
        "--signature-fraction",
        type=float,
        default=None,
        help=(
            "0<f<=1: fit each task signature from the first ceil(f*N) rows; "
            "default None = current --signature-max-samples behavior"
        ),
    )
    ap.add_argument("--residual-max-samples", type=int, default=500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--residual-epochs", type=int, default=None, help="test/debug override")
    ap.add_argument("--residual-lr", type=float, default=None, help="test/debug override")
    ap.add_argument("--n-confident", type=int, default=None, help="test/debug override")
    ap.add_argument("--n-boundary", type=int, default=None, help="test/debug override")
    ap.add_argument("--partition-seed", type=int, default=None, help="component-partition control seed")
    ap.add_argument("--tilt-lr", type=float, default=None)
    ap.add_argument("--tilt-epochs", type=int, default=None)
    ap.add_argument("--tilt-tau", type=float, default=None)
    ap.add_argument("--tilt-lambda", type=float, default=None)
    ap.add_argument("--stability-samples-per-task", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main() -> None:
    build(parser().parse_args())


if __name__ == "__main__":
    main()
