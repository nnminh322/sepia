#!/usr/bin/env python3
"""Orchestrate the seven crossed T5-Large SuperNI ablations.

Examples:

  # Validate the complete O1/O2 launch matrix without training.
  python run_t5_ablation_study.py --order both --ablation all --dry-run

  # Run only the no-rarity expert ablation on Order 1.
  python run_t5_ablation_study.py --order superni_order1 --ablation no_rarity

  # Train/build that source independently, then evaluate it after artifacts are gathered.
  python run_t5_ablation_study.py --order superni_order1 --ablation no_rarity --stage prepare
  python run_t5_ablation_study.py --order superni_order1 --ablation no_rarity --stage evaluate

The ordinary ``run_t5_sepia_cl.sh`` path remains the source of model training and
generation. This wrapper only resolves official presets, builds router-only prefix
checkpoints, and selects independent expert/router sources for evaluation.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sigroute.ablation.config import (  # noqa: E402
    ABLATION_ROWS,
    EXPERT_RUN_KEY,
    ORDERS,
    ROUTER_PRESETS,
    ROUTER_RUN_KEY,
    ablation_row,
    expert_environment,
    normalize_ablation,
    normalize_order,
    order_benchmark,
    order_tag,
    planned_run_names,
)
from src.sigroute.evaluation.metrics_cl import cal_continue_learning_metrics  # noqa: E402
from src.sigroute.router.router import TBDPENRouter  # noqa: E402
from run_continual_routing import evaluate_seen_tasks  # noqa: E402

# Benchmark tag (order_benchmark) → on-disk data/embedding subdirectory name.
_BENCHMARK_SUBDIR = {"superni": "SuperNI", "long": "Long_Sequence"}


def _load_ready_metrics(base_dir: Path, run_name: str, order: str) -> dict[str, object]:
    """Load a completed continual matrix into one copy-ready result record."""

    tasks = list(ORDERS[order])
    metric_name = "eval_rougeL" if order_benchmark(order) == "superni" else "exact_match"
    scores: list[list[float]] = []
    for round_idx, current_task in enumerate(tasks, 1):
        result_path = (
            base_dir / run_name / "outputs" / f"{round_idx}-{current_task}" / "all_results.json"
        )
        if not result_path.is_file():
            raise FileNotFoundError(f"Missing completed ablation result: {result_path}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        row: list[float] = []
        for task in tasks[:round_idx]:
            key = f"predict_{metric_name}_for_{task}"
            if key not in result:
                raise KeyError(f"Missing metric {key!r} in {result_path}")
            row.append(float(result[key]))
        row.extend([0.0] * (len(tasks) - round_idx))
        scores.append(row)
    raw = cal_continue_learning_metrics(scores)
    return {
        "order": order,
        "run_name": run_name,
        "metric": "rougeL" if metric_name == "eval_rougeL" else "exact_match",
        "AP": float(raw["Cl"]),
        "FT": float(raw["Fgt"]),
        "Fwt": float(raw["Fwt"]),
        "BWT": float(raw["Bwt"]),
    }


def _print_ready_metrics(order: str, row_name: str, run_name: str) -> None:
    record = _load_ready_metrics(ROOT / "outputs/logs_and_outputs", run_name, order)
    record["ablation"] = row_name
    print("\n[ablation-ready] ===== READY-TO-COPY =====", flush=True)
    print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)


def _router_embedding_dir(args: argparse.Namespace, order: str) -> Path:
    model_short = args.model.rstrip("/").split("/")[-1]
    return ROOT / "data/embeddings_t5" / model_short / _BENCHMARK_SUBDIR[order_benchmark(order)]


def _ensure_router_test_embeddings(args: argparse.Namespace, order: str) -> Path:
    """Materialize the test-side routing probe used by router-only ablations."""

    embedding_dir = _router_embedding_dir(args, order)
    missing = [
        task for task in ORDERS[order]
        if not (embedding_dir / task / "test.npz").is_file()
    ]
    if not missing:
        return embedding_dir
    command = [
        sys.executable,
        str(ROOT / "src/sigroute/embeddings/extract_t5.py"),
        "--model",
        args.model,
        "--data_root",
        str(args.data_dir),
        "--output_dir",
        str(ROOT / "data/embeddings_t5"),
        "--benchmarks",
        _BENCHMARK_SUBDIR[order_benchmark(order)],
        "--max_length",
        "512",
        "--batch_size",
        "64",
        "--splits",
        "test",
    ]
    _run(command, env_updates={"CUDA_VISIBLE_DEVICES": args.gpu_ids})
    still_missing = [
        task for task in ORDERS[order]
        if not (embedding_dir / task / "test.npz").is_file()
    ]
    if still_missing:
        raise SystemExit(
            "Router score cannot be computed; missing test embeddings for: "
            + ", ".join(still_missing)
        )
    return embedding_dir


def _ensure_router_dev_embeddings(args: argparse.Namespace, order: str) -> Path:
    """Materialize held-out dev embeddings required by learned tilt rows."""

    embedding_dir = _router_embedding_dir(args, order)
    missing = [
        task for task in ORDERS[order]
        if not (embedding_dir / task / "dev.npz").is_file()
    ]
    if not missing:
        return embedding_dir
    command = [
        sys.executable,
        str(ROOT / "src/sigroute/embeddings/extract_t5.py"),
        "--model", args.model,
        "--data_root", str(args.data_dir),
        "--output_dir", str(ROOT / "data/embeddings_t5"),
        "--benchmarks", _BENCHMARK_SUBDIR[order_benchmark(order)],
        "--max_length", "512",
        "--batch_size", "64",
        "--splits", "dev",
    ]
    _run(command, env_updates={"CUDA_VISIBLE_DEVICES": args.gpu_ids})
    still_missing = [
        task for task in ORDERS[order]
        if not (embedding_dir / task / "dev.npz").is_file()
    ]
    if still_missing:
        raise SystemExit("Missing learned-router dev embeddings: " + ", ".join(still_missing))
    return embedding_dir


def _router_ready_record(
    args: argparse.Namespace,
    order: str,
    row_name: str,
    router_run: str,
) -> dict[str, object]:
    tasks = list(ORDERS[order])
    embedding_dir = _ensure_router_test_embeddings(args, order)
    saved = (
        ROOT / "outputs/logs_and_outputs" / router_run / "outputs"
        / f"{len(tasks)}-{tasks[-1]}" / "saved_weights"
    )
    for filename in ("tbdpen_stats.npz", "tbdpen_energy.pt"):
        if not (saved / filename).is_file():
            raise SystemExit(f"Missing prepared router artifact: {saved / filename}")
    first_test = embedding_dir / tasks[0] / "test.npz"
    with np.load(first_test, allow_pickle=False) as data:
        embeddings = np.asarray(data["embeddings"])
    if embeddings.ndim != 2 or embeddings.shape[1] < 1:
        raise SystemExit(f"Invalid test embeddings: {first_test}")
    router = TBDPENRouter(
        d=int(embeddings.shape[1]),
        device="cpu",
        deterministic_inference=True,
    )
    router.load(str(saved))
    router.deterministic_inference = True
    metrics = evaluate_seen_tasks(
        router=router,
        embedding_dir=embedding_dir,
        seen_tasks=tasks,
        split="test",
        batch_size=512,
    )
    total = int(metrics["total"])
    correct = int(metrics["correct"])
    record = {
        "order": order,
        "ablation": row_name,
        "run_name": router_run,
        "metric": "routing_micro_accuracy",
        "score": float(metrics["micro_accuracy"]),
        "score_percent": 100.0 * float(metrics["micro_accuracy"]),
        "routing_macro_accuracy": float(metrics["macro_accuracy"]),
        "correct": correct,
        "errors": total - correct,
        "total": total,
        "K_t_by_task": {
            task: len(router.signatures[task].components) for task in tasks
        },
        "router_mode": router.router_mode,
        "tilt_objective": router.tilt_objective,
    }
    # Every router-only cell reports the causal capture behavior needed to
    # evaluate the replacement stability term, without requiring a LoRA bank.
    from src.sigroute.ablation.routing_gate import (
        analyze_causal_prefixes,
        final_direction_report,
    )

    has_all_prefixes = all(
        (
            ROOT / "outputs/logs_and_outputs" / router_run / "outputs"
            / f"{idx}-{task}" / "saved_weights" / "tbdpen_stats.npz"
        ).is_file()
        for idx, task in enumerate(tasks, 1)
    )
    if has_all_prefixes:
        emb_by_task = {}
        for task in tasks:
            with np.load(embedding_dir / task / "test.npz", allow_pickle=False) as data:
                emb_by_task[task] = np.asarray(data["embeddings"], dtype=np.float32)
        retention, _, decisions = analyze_causal_prefixes(
            ROOT / "outputs/logs_and_outputs" / router_run,
            tasks,
            emb_by_task,
            None,
        )
        record["causal_own_task_retention"] = retention
        record["direction"] = final_direction_report(tasks, decisions)
    diagnostics_path = saved / "ocrg_diagnostics.json"
    if diagnostics_path.is_file():
        record["final_round_tilt_diagnostics"] = json.loads(
            diagnostics_path.read_text(encoding="utf-8")
        )
    return record


def _print_router_ready_metrics(
    args: argparse.Namespace,
    order: str,
    row_name: str,
    router_run: str,
) -> None:
    record = _router_ready_record(args, order, row_name, router_run)
    print("\n[ablation-router-ready] ===== READY-TO-COPY =====", flush=True)
    print(
        f"{row_name}: routing_accuracy={record['score_percent']:.2f}% "
        f"errors={record['errors']}/{record['total']}",
        flush=True,
    )
    if "causal_own_task_retention" in record:
        retention = record["causal_own_task_retention"]
        direction = record["direction"]
        print(
            f"{row_name}: capture_drop={100.0 * retention['own_task_capture_drop']:.4f}pp "
            f"captures={retention['new_node_capture_transitions']} "
            f"recoveries={retention['recovery_transitions']} "
            f"new->old={direction['new_query_to_older_expert']} "
            f"old->new={direction['old_query_to_newer_expert']}",
            flush=True,
        )
    if "final_round_tilt_diagnostics" in record:
        diagnostics = record["final_round_tilt_diagnostics"]
        print(
            f"{row_name}: dev_expected_loss_delta={diagnostics['expected_loss_delta']:.6f} "
            f"old_capture_p={diagnostics['mean_new_probability_on_old_before']:.6f}"
            f"->{diagnostics['mean_new_probability_on_old_after']:.6f}",
            flush=True,
        )
    print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)


def _validate_static_inputs(args: argparse.Namespace, orders: list[str]) -> None:
    required_programs = [
        ROOT / "scripts" / "run_t5_sepia_cl.sh",
        ROOT / "entrypoints" / "run_t5_sepia.py",
        args.config,
    ]
    missing = [str(path) for path in required_programs if not Path(path).is_file()]
    data_root = Path(args.data_dir)
    checked_data: set[Path] = set()
    config_count = 0
    for order in orders:
        benchmark = order_benchmark(order)
        config_root = ROOT / f"data/t5_configs/gen_script_{benchmark}_{order_tag(order)}_t5_configs"
        data_subdir = _BENCHMARK_SUBDIR[benchmark]
        for task in ORDERS[order]:
            for split in ("train", "dev", "test"):
                paths = (
                    config_root / task / f"{split}_tasks.json",
                    data_root / data_subdir / task / f"{split}.json",
                )
                for path in paths:
                    if not path.is_file():
                        missing.append(str(path))
                        continue
                    if path in checked_data:
                        continue
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                    except Exception as exc:
                        raise SystemExit(f"Invalid JSON in static preflight: {path}: {exc}") from exc
                    if payload in (None, [], {}):
                        raise SystemExit(f"Empty JSON in static preflight: {path}")
                    checked_data.add(path)
                config_count += 1
    if missing:
        preview = "\n  ".join(missing[:8])
        raise SystemExit(f"Static ablation preflight found missing inputs:\n  {preview}")
    if not args.dry_run:
        try:
            transformers = importlib.import_module("transformers")
            torch = importlib.import_module("torch")
        except Exception as exc:
            raise SystemExit(
                "The active Python environment cannot import torch/transformers. "
                f"Activate the GPU training environment first: {exc}"
            ) from exc
        if not args.allow_cpu and not torch.cuda.is_available():
            raise SystemExit(
                "CUDA is not available in the active Python environment. "
                "T5-Large training requires a GPU; use --allow-cpu only for a deliberate smoke test."
            )
        print(
            f"[ablation-suite] runtime preflight OK: torch={torch.__version__}, "
            f"transformers={transformers.__version__}, cuda={torch.cuda.is_available()}"
        )
    print(
        f"[ablation-suite] static preflight OK: {config_count} task-config splits, "
        f"data={data_root}"
    )


def _protocol_environment(args: argparse.Namespace, expert_variant: str, order: str) -> dict[str, str]:
    """Resolve the official paired protocol instead of inheriting machine defaults."""

    env = expert_environment(expert_variant)
    env.update(
        {
            "SEED": str(args.seed),
            # LoRA rank follows the GainLoRA baseline per benchmark: SuperNI r=4,
            # Long_Sequence r=8. Pinned here so the paired bank matches Full.
            "LORA_R": "8" if order_benchmark(order) == "long" else "4",
            "TBDPEN_T5_ROUTER_SEED": str(args.seed),
            "BSZ": str(args.train_bsz),
            "GA": str(args.gradient_accumulation),
            "EVAL_BSZ": str(args.eval_bsz),
            "EVAL_EVERY": str(args.eval_every),
            "SUPERNI_EPOCHS": str(args.epochs),
            "BF16": "1" if args.bf16 else "0",
            "GRAD_CKPT": "1" if args.gradient_checkpointing else "0",
            "T5_ABLATION_ALLOW_LEGACY_FULL": "1" if args.allow_legacy_full else "0",
        }
    )
    return env


def _run(command: list[str], *, env_updates: dict[str, str] | None = None) -> None:
    env_updates = env_updates or {}
    prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in sorted(env_updates.items()))
    printable = shlex.join(command)
    print(f"\n[ablation-suite] $ {prefix + ' ' if prefix else ''}{printable}", flush=True)
    env = os.environ.copy()
    # The suite owns the complete TBDPEN_T5 namespace.  Remove stale knobs from
    # an interactive shell before applying the fully resolved row preset.
    for key in list(env):
        if key.startswith("TBDPEN_T5_"):
            del env[key]
    env.update(env_updates)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def _main_runner_command(
    args: argparse.Namespace,
    *,
    order: str,
    phase: str,
    run_name: str,
    ablation_name: str,
    expert_run: str | None = None,
    router_run: str | None = None,
    eval_run: str | None = None,
    prediction_cache_dir: Path | None = None,
    strict_eval_sources: bool = False,
) -> list[str]:
    command = [
        "bash",
        str(ROOT / "scripts" / "run_t5_sepia_cl.sh"),
        "--order",
        order,
        "--model",
        args.model,
        "--config",
        str(args.config),
        "--run_name",
        run_name,
        "--phase",
        phase,
        "--gpu_ids",
        args.gpu_ids,
        "--ablation_name",
        ablation_name,
    ]
    if args.data_dir is not None:
        command += ["--data_dir", str(args.data_dir)]
    if expert_run is not None:
        command += ["--expert_run", expert_run]
    if router_run is not None:
        command += ["--router_run", router_run]
    if eval_run is not None:
        command += ["--eval_run", eval_run]
    if prediction_cache_dir is not None:
        command += ["--prediction_cache_dir", str(prediction_cache_dir)]
    if strict_eval_sources:
        command.append("--strict_eval_sources")
    if args.dry_run:
        command.append("--dry_run")
    return command


def _train_expert_bank(
    args: argparse.Namespace,
    *,
    order: str,
    expert_variant: str,
    run_name: str,
    router_run: str,
) -> None:
    env = _protocol_environment(args, expert_variant, order)
    _run(
        _main_runner_command(
            args,
            order=order,
            phase="train",
            run_name=run_name,
            ablation_name=f"expert_{expert_variant}",
            router_run=router_run,
        ),
        env_updates=env,
    )


def _build_router(
    args: argparse.Namespace,
    *,
    order: str,
    router_variant: str,
    run_name: str,
    full_run_name: str,
) -> None:
    model_short = args.model.rstrip("/").split("/")[-1]
    embedding_dir = ROOT / "data/embeddings_t5" / model_short / _BENCHMARK_SUBDIR[order_benchmark(order)]
    preset = ROUTER_PRESETS[router_variant]
    if preset.router_mode == "tilt" and not args.dry_run:
        _ensure_router_dev_embeddings(args, order)
    command = [
        sys.executable,
        str(ROOT / "src/sigroute/ablation/router_build.py"),
        "--order",
        order,
        "--variant",
        router_variant,
        "--embedding-dir",
        str(embedding_dir),
        "--run-dir",
        str(ROOT / "outputs/logs_and_outputs" / run_name),
        "--seed",
        str(args.seed),
        "--signature-max-samples",
        "0",
        "--residual-max-samples",
        str(args.residual_max_samples),
        "--device",
        "cpu",
    ]
    if preset.router_mode == "tilt":
        if args.regret_cache_dir is None:
            raise SystemExit(
                f"Ablation {router_variant} requires --regret-cache-dir built from held-out dev"
            )
        command += [
            "--regret-cache-dir", str(args.regret_cache_dir),
            "--regret-loss-key", args.regret_loss_key,
        ]
    if router_variant in {"gaussian_score", "no_topology_witness"}:
        command += [
            "--bootstrap-run-dir",
            str(ROOT / "outputs/logs_and_outputs" / full_run_name),
        ]
    if args.dry_run:
        command.append("--dry-run")
    _run(command)


def _evaluate_row(
    args: argparse.Namespace,
    *,
    order: str,
    row_name: str,
    expert_run: str,
    router_run: str,
    eval_run: str,
) -> None:
    cache = ROOT / "outputs/logs_and_outputs" / expert_run / "outputs" / "pred_cache"
    env = _protocol_environment(args, ablation_row(row_name).expert_variant, order)
    _run(
        _main_runner_command(
            args,
            order=order,
            phase="eval",
            run_name=eval_run,
            ablation_name=row_name,
            expert_run=expert_run,
            router_run=router_run,
            eval_run=eval_run,
            prediction_cache_dir=cache,
            strict_eval_sources=True,
        ),
        env_updates=env,
    )


def _selected_rows(ablation: str) -> list[str]:
    if ablation == "all":
        return list(ABLATION_ROWS)
    if ablation == "full":
        return []
    return [ablation]


def _extract_embeddings(
    args: argparse.Namespace,
    *,
    order: str,
    run_name: str,
) -> None:
    """Materialize the shared frozen-encoder cache without training an expert."""

    _run(
        _main_runner_command(
            args,
            order=order,
            phase="extract",
            run_name=run_name,
            ablation_name="router_embedding_cache",
        ),
        env_updates=_protocol_environment(args, "full", order),
    )


def _prepare_offline_full_router(
    args: argparse.Namespace,
    *,
    order: str,
    names: dict[str, str],
) -> None:
    """Build the Full causal router from embeddings, independent of Full experts."""

    _extract_embeddings(args, order=order, run_name=names["router_full_offline"])
    _build_router(
        args,
        order=order,
        router_variant="full",
        run_name=names["router_full_offline"],
        full_run_name=names["router_full_offline"],
    )


def _evaluate_full_reference(
    args: argparse.Namespace,
    *,
    order: str,
    run_name: str,
) -> None:
    cache = ROOT / "outputs/logs_and_outputs" / run_name / "outputs" / "pred_cache"
    _run(
        _main_runner_command(
            args,
            order=order,
            phase="eval",
            run_name=run_name,
            ablation_name="full",
            expert_run=run_name,
            router_run=run_name,
            eval_run=run_name,
            prediction_cache_dir=cache,
            strict_eval_sources=True,
        ),
        env_updates=_protocol_environment(args, "full", order),
    )


def _require_full_source(
    run_name: str,
    order: str,
    *,
    expert: bool,
    router: bool,
    allow_legacy: bool,
) -> None:
    missing: list[str] = []
    for round_number, task in enumerate(ORDERS[order], 1):
        saved = ROOT / "outputs/logs_and_outputs" / run_name / "outputs" / f"{round_number}-{task}" / "saved_weights"
        if expert:
            for filename in ("lora_weights_A.pt", "lora_weights_B.pt"):
                path = saved / filename
                if not path.is_file() or path.stat().st_size < 256:
                    missing.append(str(path))
        if router:
            for filename in ("tbdpen_stats.npz", "tbdpen_energy.pt"):
                path = saved / filename
                if not path.is_file() or path.stat().st_size < 256:
                    missing.append(str(path))
        manifest = saved / "ablation_manifest.json"
        if (expert or router) and not allow_legacy and not manifest.is_file():
            missing.append(str(manifest))
    if missing:
        role = "/".join(name for name, enabled in (("expert", expert), ("router", router)) if enabled)
        preview = "\n  ".join(missing[:4])
        raise SystemExit(
            f"Full {role} source {run_name!r} is incomplete before this ablation. "
            f"First missing/placeholder artifacts:\n  {preview}\n"
            "Run --ablation full first, or pass --full-run pointing to a complete run."
            " Add --allow-legacy-full only after manually verifying an old run's model and protocol."
        )


def _full_run_override(args: argparse.Namespace, order: str) -> str | None:
    """Resolve a Full source without aliasing Long O3/O4 to SuperNI O2."""

    if args.full_run:
        return args.full_run
    if order == "superni_order1":
        return args.full_run_o1
    if order == "superni_order2":
        return args.full_run_o2
    return None


def run_order(args: argparse.Namespace, order: str, ablation: str) -> None:
    names = dict(planned_run_names(args.prefix, order, args.seed))
    override = _full_run_override(args, order)
    if override:
        names["full"] = override
    rows = _selected_rows(ablation)
    include_full_reference = ablation in {"full", "all"}

    print(f"\n{'=' * 78}\n[ablation-suite] order={order} rows={['full'] if include_full_reference else []}{rows}")
    print("[ablation-suite] resolved runs:")
    for key, value in names.items():
        print(f"  {key:36s} {value}")

    required_experts = {ablation_row(row).expert_variant for row in rows}
    required_routers = {ablation_row(row).router_variant for row in rows}

    if not args.dry_run and not include_full_reference:
        _require_full_source(
            names["full"],
            order,
            expert=True,
            router=True,
            allow_legacy=args.allow_legacy_full,
        )
        # Run the Full train phase as a read/skip audit.  The shell validates
        # every manifest, source hash and protocol field; no expert is retrained.
        _train_expert_bank(
            args,
            order=order,
            expert_variant="full",
            run_name=names["full"],
            router_run=names["full"],
        )

    if include_full_reference:
        _train_expert_bank(
            args,
            order=order,
            expert_variant="full",
            run_name=names["full"],
            router_run=names["full"],
        )
        # Use the ordinary Full artifacts as both sources. Strict checks add only
        # provenance validation; model/router behavior is unchanged.
        _evaluate_full_reference(args, order=order, run_name=names["full"])
        if not args.dry_run:
            _print_ready_metrics(order, "full", names["full"])

    for expert_variant in ("ce_only", "no_rarity", "no_boundary", "full_dr"):
        if expert_variant not in required_experts:
            continue
        _train_expert_bank(
            args,
            order=order,
            expert_variant=expert_variant,
            run_name=names[EXPERT_RUN_KEY[expert_variant]],
            router_run=names["full"],
        )

    # Router-only rows need the frozen train embedding cache. An individual
    # router ablation can therefore prepare it without touching any expert.
    if any(router != "full" for router in required_routers):
        env = _protocol_environment(args, "full", order)
        _run(
            _main_runner_command(
                args,
                order=order,
                phase="extract",
                run_name=names["full"],
                ablation_name="router_embedding_cache",
            ),
            env_updates=env,
        )

    for router_variant in ROUTER_PRESETS:
        if router_variant == "full":
            continue
        if router_variant not in required_routers:
            continue
        _build_router(
            args,
            order=order,
            router_variant=router_variant,
            run_name=names[ROUTER_RUN_KEY[router_variant]],
            full_run_name=names["full"],
        )

    for row_name in rows:
        row = ablation_row(row_name)
        _evaluate_row(
            args,
            order=order,
            row_name=row_name,
            expert_run=names[EXPERT_RUN_KEY[row.expert_variant]],
            router_run=names[ROUTER_RUN_KEY[row.router_variant]],
            eval_run=names[f"eval_{row_name}"],
        )
        if not args.dry_run:
            _print_ready_metrics(order, row_name, names[f"eval_{row_name}"])


def run_order_prepare(args: argparse.Namespace, order: str, ablation: str) -> None:
    """Create only the source owned by each row; never require a Full run first."""

    names = dict(planned_run_names(args.prefix, order, args.seed))
    override = _full_run_override(args, order)
    if override:
        names["full"] = override
    rows = _selected_rows(ablation)

    print(f"\n{'=' * 78}\n[ablation-suite] stage=prepare order={order} rows={rows or ['full']}")
    print("[ablation-suite] prepare does not compute AP/FT and does not require Full first")
    for key, value in names.items():
        print(f"  {key:36s} {value}")

    if ablation in {"full", "all"}:
        _train_expert_bank(
            args,
            order=order,
            expert_variant="full",
            run_name=names["full"],
            router_run=names["full"],
        )

    required_experts = {ablation_row(row).expert_variant for row in rows}
    required_routers = {ablation_row(row).router_variant for row in rows}
    needs_offline_full = bool(
        required_experts.intersection({"ce_only", "no_rarity", "no_boundary", "full_dr"})
        or required_routers.intersection({"gaussian_score", "no_topology_witness"})
    )
    if needs_offline_full:
        _prepare_offline_full_router(args, order=order, names=names)

    for expert_variant in ("ce_only", "no_rarity", "no_boundary", "full_dr"):
        if expert_variant not in required_experts:
            continue
        _train_expert_bank(
            args,
            order=order,
            expert_variant=expert_variant,
            run_name=names[EXPERT_RUN_KEY[expert_variant]],
            router_run=names["router_full_offline"],
        )

    router_variants = required_routers.difference({"full"})
    if router_variants and not needs_offline_full:
        first_variant = next(
            variant for variant in ROUTER_PRESETS if variant in router_variants
        )
        _extract_embeddings(
            args,
            order=order,
            run_name=names[ROUTER_RUN_KEY[first_variant]],
        )
    for router_variant in ROUTER_PRESETS:
        if router_variant == "full":
            continue
        if router_variant not in router_variants:
            continue
        _build_router(
            args,
            order=order,
            router_variant=router_variant,
            run_name=names[ROUTER_RUN_KEY[router_variant]],
            full_run_name=names["router_full_offline"],
        )

    if rows and required_experts == {"full"}:
        print(
            "[ablation-suite] router-only source prepared. Existing Full expert weights "
            "are needed only for end-to-end AP/FT; routing score follows now."
        )
        if not args.dry_run:
            for row_name in rows:
                row = ablation_row(row_name)
                if row.router_variant == "full":
                    continue
                _print_router_ready_metrics(
                    args,
                    order,
                    row_name,
                    names[ROUTER_RUN_KEY[row.router_variant]],
                )


def run_order_evaluate(args: argparse.Namespace, order: str, ablation: str) -> None:
    """Cross-evaluate already prepared independent expert/router sources."""

    names = dict(planned_run_names(args.prefix, order, args.seed))
    override = _full_run_override(args, order)
    if override:
        names["full"] = override
    rows = _selected_rows(ablation)
    include_full_reference = ablation in {"full", "all"}
    displayed_rows = (["full"] if include_full_reference else []) + rows

    print(
        f"\n{'=' * 78}\n[ablation-suite] stage=evaluate order={order} "
        f"rows={displayed_rows}"
    )
    if include_full_reference:
        if not args.dry_run:
            _require_full_source(
                names["full"],
                order,
                expert=True,
                router=True,
                allow_legacy=args.allow_legacy_full,
            )
        _evaluate_full_reference(args, order=order, run_name=names["full"])
        if not args.dry_run:
            _print_ready_metrics(order, "full", names["full"])

    for row_name in rows:
        row = ablation_row(row_name)
        if row.expert_variant == "full" and not args.dry_run:
            try:
                _require_full_source(
                    names["full"],
                    order,
                    expert=True,
                    router=False,
                    allow_legacy=args.allow_legacy_full,
                )
            except SystemExit as exc:
                # Router-only controls have a valid, directly measurable task
                # routing score without loading any LoRA expert.  Do not turn a
                # completed K/graph/witness ablation into a scoreless failure
                # merely because the optional end-to-end expert bank is absent.
                if row.router_variant != "full":
                    router_run = names[ROUTER_RUN_KEY[row.router_variant]]
                    print(
                        "[ablation-suite] Full expert bank unavailable; "
                        "printing the self-contained router result instead of AP/FT."
                    )
                    print(f"[ablation-suite] AP/FT unavailable reason: {exc}")
                    _print_router_ready_metrics(args, order, row_name, router_run)
                    continue
                raise
        router_run = (
            names["router_full_offline"]
            if row.router_variant == "full"
            else names[ROUTER_RUN_KEY[row.router_variant]]
        )
        _evaluate_row(
            args,
            order=order,
            row_name=row_name,
            expert_run=names[EXPERT_RUN_KEY[row.expert_variant]],
            router_run=router_run,
            eval_run=names[f"eval_{row_name}"],
        )
        if not args.dry_run:
            _print_ready_metrics(order, row_name, names[f"eval_{row_name}"])


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--order",
        default="both",
        help="superni_order1/2, long_order3/4, or both SuperNI orders",
    )
    ap.add_argument(
        "--ablation",
        default="all",
        help="one paper row, one opt-in router control, full, or all paper rows",
    )
    ap.add_argument(
        "--stage",
        choices=("all", "prepare", "evaluate"),
        default="all",
        help=(
            "all preserves the original one-shot crossed run; prepare independently "
            "trains/builds sources; evaluate computes AP/FT from gathered sources"
        ),
    )
    ap.add_argument("--prefix", default="sigroute", help="run-name prefix")
    ap.add_argument("--model", default="google-t5/t5-large")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/t5_sepia_defaults.env")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/CL_Benchmark")
    ap.add_argument("--gpu-ids", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-bsz", type=int, default=8, help="official T5-Large micro-batch")
    ap.add_argument("--gradient-accumulation", type=int, default=2)
    ap.add_argument("--eval-bsz", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="permit a real CPU smoke run")
    ap.add_argument("--residual-max-samples", type=int, default=500)
    ap.add_argument(
        "--regret-cache-dir",
        type=Path,
        default=None,
        help="held-out dev expert-loss cache for proper-logistic/O-CRG router rows",
    )
    ap.add_argument(
        "--regret-loss-key",
        choices=("decoded_losses", "nll_losses"),
        default="decoded_losses",
    )
    ap.add_argument(
        "--full-run",
        default=None,
        help="reuse/override the Full run for the selected single order (including Long O3/O4)",
    )
    ap.add_argument("--full-run-o1", default=None, help="reuse/override the Full Order-1 run name")
    ap.add_argument("--full-run-o2", default=None, help="reuse/override the Full Order-2 run name")
    ap.add_argument(
        "--allow-legacy-full",
        action="store_true",
        help="reuse a Full run without ablation manifests after manual protocol verification",
    )
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main() -> None:
    args = parser().parse_args()
    if not args.data_dir.is_absolute():
        args.data_dir = (ROOT / args.data_dir).resolve()
    if not args.config.is_absolute():
        args.config = (ROOT / args.config).resolve()
    if args.regret_cache_dir is not None and not args.regret_cache_dir.is_absolute():
        args.regret_cache_dir = (ROOT / args.regret_cache_dir).resolve()
    try:
        ablation = normalize_ablation(args.ablation)
        if args.order.strip().lower() == "both":
            orders = ["superni_order1", "superni_order2"]
        else:
            orders = [normalize_order(args.order)]
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.full_run and len(orders) != 1:
        raise SystemExit("--full-run is unambiguous only with one selected order")

    # This suite's expert-training protocol is the published SuperNI protocol.
    # Long is supported here only for router-only source preparation/cross-eval
    # against a separately validated headline expert bank (effective batch 32,
    # 10 epochs). Fail closed instead of silently training a mislabeled Long Full.
    long_orders = [order for order in orders if order_benchmark(order) == "long"]
    if long_orders and args.stage == "all":
        raise SystemExit(
            "Long ablations require --stage prepare/evaluate with an existing "
            "headline Full bank; --stage all uses the SuperNI expert protocol"
        )
    if long_orders and args.stage == "prepare":
        selected = _selected_rows(ablation)
        needs_long_expert_training = (
            ablation in {"full", "all"}
            or any(ablation_row(row).expert_variant != "full" for row in selected)
        )
        if needs_long_expert_training:
            raise SystemExit(
                "Long prepare currently supports router-only rows. Train Long "
                "expert ablations with a separately named 10-epoch/effective-batch-32 protocol."
            )

    _validate_static_inputs(args, orders)

    if args.model.rstrip("/").split("/")[-1] != "t5-large":
        raise SystemExit(
            "This official suite is locked to google-t5/t5-large. "
            "Use --model google-t5/t5-large or create a separately named protocol."
        )
    if args.residual_max_samples != 500:
        raise SystemExit(
            f"Official router ablations require residual cap=500, got "
            f"{args.residual_max_samples}"
        )
    if min(args.train_bsz, args.gradient_accumulation, args.eval_bsz, args.epochs) <= 0:
        raise SystemExit("Batch sizes, gradient accumulation, and epochs must be positive")
    if args.train_bsz == 1:
        raise SystemExit(
            "Official rarity/boundary ablations reject train_bsz=1: per-microbatch "
            "weight normalization would collapse the weighting signal."
        )
    if args.allow_legacy_full:
        print(
            "[ablation-suite] WARNING: legacy Full has no machine-verifiable base-model, "
            "batch, checkpoint-selection, or router-seed provenance. Router-side rows are "
            "strictly paired only when Full was produced by this suite."
        )
    if (
        args.train_bsz,
        args.gradient_accumulation,
        args.eval_bsz,
        args.eval_every,
        args.epochs,
    ) != (8, 2, 64, 5, 30):
        print(
            "[ablation-suite] WARNING: non-official training protocol; do not mix "
            "these rows with the default Full reference"
        )
    for order in orders:
        if args.stage == "all":
            run_order(args, order, ablation)
        elif args.stage == "prepare":
            run_order_prepare(args, order, ablation)
        else:
            run_order_evaluate(args, order, ablation)
    if ablation == "all" and args.stage in {"all", "evaluate"}:
        summary_command = [
            sys.executable,
            str(ROOT / "src/sigroute/evaluation/summarize_ablations.py"),
            "--orders",
            ",".join(orders),
            "--prefix",
            args.prefix,
            "--seed",
            str(args.seed),
            "--out-prefix",
            # was ROOT/"results" (no longer exists); results were moved under outputs/
            str(ROOT / "outputs/results" / f"{args.prefix}_t5_ablation_summary_s{args.seed}"),
            "--strict-provenance",
        ]
        if args.stage == "evaluate":
            summary_command.append("--offline-full-router")
        full_run_o1 = (
            args.full_run if orders == ["superni_order1"] else args.full_run_o1
        )
        full_run_o2 = (
            args.full_run if orders == ["superni_order2"] else args.full_run_o2
        )
        if full_run_o1:
            summary_command += ["--full-run-o1", full_run_o1]
        if full_run_o2:
            summary_command += ["--full-run-o2", full_run_o2]
        if args.dry_run:
            summary_command.append("--dry-run")
        _run(summary_command)


if __name__ == "__main__":
    main()
