#!/usr/bin/env python3
"""Replay TRACE continual routing from cached embeddings only."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


THIS_DIR = Path(__file__).resolve().parent
TIL_DIR = THIS_DIR.parent
SRC_DIR = TIL_DIR / "src"
for path in (TIL_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.sigroute.router.legacy_sepia import SEPIARouter  # noqa: E402
from src.sigroute.router.router import TBDPENRouter  # noqa: E402


TRACE_ORDERS = {
    "order1": [
        "C-STANCE",
        "FOMC",
        "MeetingBank",
        "Py150",
        "ScienceQA",
        "NumGLUE-cm",
        "NumGLUE-ds",
        "20Minuten",
    ],
    "order2": [
        "NumGLUE-cm",
        "NumGLUE-ds",
        "FOMC",
        "20Minuten",
        "C-STANCE",
        "Py150",
        "MeetingBank",
        "ScienceQA",
    ],
}


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_tasks(order: str, task_order: str | None) -> list[str]:
    if task_order:
        return parse_csv(task_order)
    key = order.lower()
    if key in {"trace1", "tracer1", "canonical", "standard"}:
        key = "order1"
    if key in {"trace2", "tracer2"}:
        key = "order2"
    if key not in TRACE_ORDERS:
        raise ValueError(f"Unknown order={order!r}; use order1/order2 or --task_order")
    return list(TRACE_ORDERS[key])


_EMBEDDING_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def load_embeddings(embedding_dir: Path, task_name: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    split = "dev" if split in {"eval", "validation"} else split
    path = embedding_dir / task_name / f"{split}.npz"
    cache_key = str(path.resolve())
    if cache_key in _EMBEDDING_CACHE:
        return _EMBEDDING_CACHE[cache_key]

    if not path.exists():
        raise FileNotFoundError(f"Missing embedding file: {path}")
    data = np.load(path, allow_pickle=True)
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    if "task_names" in data:
        labels = np.asarray(data["task_names"]).astype(str)
    else:
        labels = np.array([task_name] * len(embeddings))
    _EMBEDDING_CACHE[cache_key] = (embeddings, labels)
    return embeddings, labels


def select_signature_embeddings(
    embeddings: np.ndarray,
    srt_max_emb_samples: int | None,
    srt_batch_size: int,
    runtime_sample_cap: bool,
) -> np.ndarray:
    if srt_max_emb_samples is None or srt_max_emb_samples <= 0:
        return embeddings
    cap = int(srt_max_emb_samples)
    if runtime_sample_cap:
        # Matches SRTSGWITrainer._extract_task_embeddings forward mode:
        # n_samples = min(len(train_dataset), max_samples * self.srt_batch_size)
        cap *= max(1, int(srt_batch_size))
    return embeddings[: min(len(embeddings), cap)]


def make_router(d: int, args: argparse.Namespace):
    if args.router_type == "tbdpen":
        router = TBDPENRouter(
            d=d,
            K=args.srt_K_components,
            shrinkage=args.srt_shrinkage,
            til_degradation=args.til_degradation,
            topology_k=args.topology_k,
            boundary_thresh=args.boundary_thresh,
            boundary_condition_max=args.boundary_condition_max,
            residual_hidden=args.energy_hidden,
            residual_lr=args.residual_lr,
            residual_epochs=args.residual_epochs,
            eta_boundary=args.eta_boundary,
            n_confident=args.n_confident,
            n_boundary=args.n_boundary,
            device=args.device,
            score_dist=args.score_dist,
            router_mode=args.router_mode,
            deterministic_inference=args.deterministic_inference,
            partition_mode=args.partition_mode,
            partition_seed=args.partition_seed,
        )
    elif args.router_type == "sepia":
        router = SEPIARouter(
            d=d,
            K=args.srt_K_components,
            shrinkage=args.srt_shrinkage,
            residual_lr=args.residual_lr,
            residual_epochs=args.residual_epochs,
            lambda_anchor=args.lambda_anchor,
            eta_boundary=args.eta_boundary,
            n_confident=args.n_confident,
            n_boundary=args.n_boundary,
            boundary_thresh=args.boundary_thresh,
            residual_hidden=args.energy_hidden,
            device=args.device,
        )
    else:
        raise ValueError(f"Unknown router_type={args.router_type!r}")
    return router


def route_in_batches(router, embeddings: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    preds_all: list[np.ndarray] = []
    post_all: list[np.ndarray] = []
    step = max(1, int(batch_size))
    for start in range(0, len(embeddings), step):
        preds, post = router.route(embeddings[start : start + step])
        preds_all.append(np.asarray(preds).astype(str))
        post_all.append(np.asarray(post, dtype=np.float32))
    preds = np.concatenate(preds_all, axis=0) if preds_all else np.array([], dtype=str)
    post = np.concatenate(post_all, axis=0) if post_all else np.empty((0, 0), dtype=np.float32)
    return preds, post


def evaluate_seen_tasks(
    router,
    embedding_dir: Path,
    seen_tasks: list[str],
    split: str,
    batch_size: int,
) -> dict[str, Any]:
    total = 0
    correct = 0
    per_task: dict[str, dict[str, Any]] = {}
    confusion: dict[str, dict[str, int]] = {}

    for task_name in seen_tasks:
        embeddings, labels = load_embeddings(embedding_dir, task_name, split)
        preds, _ = route_in_batches(router, embeddings, batch_size)
        task_correct = int((preds == labels).sum())
        task_total = int(len(labels))
        total += task_total
        correct += task_correct

        pred_counts: dict[str, int] = {}
        for pred in preds:
            pred_counts[str(pred)] = pred_counts.get(str(pred), 0) + 1
        confusion[task_name] = pred_counts
        per_task[task_name] = {
            "accuracy": task_correct / max(task_total, 1),
            "correct": task_correct,
            "total": task_total,
            "pred_counts": pred_counts,
        }

    macro_acc = float(np.mean([v["accuracy"] for v in per_task.values()])) if per_task else 0.0
    return {
        "micro_accuracy": correct / max(total, 1),
        "macro_accuracy": macro_acc,
        "correct": correct,
        "total": total,
        "per_task": per_task,
        "confusion": confusion,
    }


def write_outputs(output_dir: Path, args: argparse.Namespace, task_order: list[str], rounds: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "task_order": task_order,
        "rounds": rounds,
    }
    with (output_dir / "routing_results.json").open("w", encoding="utf-8") as fout:
        json.dump(payload, fout, ensure_ascii=False, indent=2)

    with (output_dir / "routing_results.csv").open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(
            fout,
            fieldnames=[
                "round",
                "task_id",
                "task_name",
                "seen_count",
                "eval_split",
                "micro_accuracy",
                "macro_accuracy",
                "correct",
                "total",
                "residual_loss",
                "residual_ce",
                "residual_boundary",
                "residual_anchor",
            ],
        )
        writer.writeheader()
        for item in rounds:
            eval_metrics = item.get("eval", {})
            residual = item.get("residual", {}) or {}
            writer.writerow(
                {
                    "round": item["round"],
                    "task_id": item["task_id"],
                    "task_name": item["task_name"],
                    "seen_count": item["seen_count"],
                    "eval_split": item.get("eval_split", ""),
                    "micro_accuracy": eval_metrics.get("micro_accuracy", ""),
                    "macro_accuracy": eval_metrics.get("macro_accuracy", ""),
                    "correct": eval_metrics.get("correct", ""),
                    "total": eval_metrics.get("total", ""),
                    "residual_loss": residual.get("residual_loss", ""),
                    "residual_ce": residual.get("residual_ce", ""),
                    "residual_boundary": residual.get("residual_boundary", ""),
                    "residual_anchor": residual.get("residual_anchor", ""),
                }
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit/replay the existing SEPIA/TBDPEN router on cached TRACE embeddings."
    )
    parser.add_argument("--embedding_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--order", type=str, default="order1")
    parser.add_argument("--task_order", type=str, default=None)
    parser.add_argument("--eval_split", type=str, default="test", choices=["train", "dev", "eval", "test"])
    parser.add_argument("--eval_every_tasks", type=int, default=1)
    parser.add_argument("--route_batch_size", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--router_type", type=str, default="tbdpen", choices=["tbdpen", "sepia"])
    parser.add_argument(
        "--srt_shrinkage",
        type=str,
        default=None,
        choices=["ss_diag", "ridge", "lw", "none"],
        help=(
            "shrinkage estimator; defaults to ss_diag for T-BDPEN and ridge "
            "for the legacy SEPIA router"
        ),
    )
    parser.add_argument("--srt_K_components", type=int, default=3)
    parser.add_argument("--score_dist", type=str, default="student_t", choices=["student_t", "gaussian"])
    parser.add_argument("--router_mode", type=str, default="full", choices=["score", "residual", "full"])
    parser.add_argument(
        "--partition_mode",
        type=str,
        default="kmeans",
        choices=["kmeans", "random_balanced"],
    )
    parser.add_argument("--partition_seed", type=int, default=42)
    parser.add_argument("--deterministic_inference", action="store_true")
    parser.add_argument("--srt_max_emb_samples", type=int, default=2000)
    parser.add_argument("--srt_batch_size", type=int, default=16)
    parser.add_argument("--runtime_sample_cap", action="store_true", default=True)
    parser.add_argument("--strict_sample_cap", dest="runtime_sample_cap", action="store_false")

    parser.add_argument("--til_degradation", action="store_true", default=True)
    parser.add_argument("--no_til_degradation", dest="til_degradation", action="store_false")
    parser.add_argument("--topology_k", type=int, default=4)
    parser.add_argument("--boundary_thresh", type=float, default=1.0)
    parser.add_argument("--boundary_condition_max", type=float, default=1e6)
    parser.add_argument("--energy_hidden", type=int, default=128)
    parser.add_argument("--residual_lr", type=float, default=1e-3)
    parser.add_argument("--residual_epochs", type=int, default=5)
    parser.add_argument("--lambda_anchor", type=float, default=0.5)
    parser.add_argument("--eta_boundary", type=float, default=0.5)
    parser.add_argument("--n_confident", type=int, default=50)
    parser.add_argument("--n_boundary", type=int, default=100)
    parser.add_argument("--no_residual", action="store_true")
    parser.add_argument(
        "--residual_max_samples",
        type=int,
        default=0,
        help="opt-in cap for residual fitting only; 0 preserves the historical behavior",
    )
    parser.add_argument("--save_router", action="store_true")
    parser.add_argument("--save_round_routers", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.srt_shrinkage is None:
        args.srt_shrinkage = "ss_diag" if args.router_type == "tbdpen" else "ridge"
    elif args.router_type == "sepia" and args.srt_shrinkage == "ss_diag":
        parser.error(
            "--srt_shrinkage ss_diag is implemented only by T-BDPEN; "
            "use --srt_shrinkage ridge with --router_type sepia"
        )
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    task_order = resolve_tasks(args.order, args.task_order)
    first_train, _ = load_embeddings(args.embedding_dir, task_order[0], "train")
    if first_train.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {first_train.shape}")

    router = make_router(d=int(first_train.shape[1]), args=args)
    if hasattr(router, "rng"):
        router.rng = np.random.default_rng(args.seed)

    rounds: list[dict[str, Any]] = []
    eval_every = max(1, int(args.eval_every_tasks))
    for task_idx, task_name in enumerate(task_order):
        train_embeddings, _ = load_embeddings(args.embedding_dir, task_name, "train")
        h_signature = select_signature_embeddings(
            train_embeddings,
            args.srt_max_emb_samples,
            args.srt_batch_size,
            args.runtime_sample_cap,
        )
        sig = router.add_task(task_id=task_name, h_train=h_signature)
        h_residual = h_signature
        if args.residual_max_samples > 0:
            h_residual = h_residual[: args.residual_max_samples]
        residual_metrics = {}
        if not args.no_residual and args.router_mode != "score":
            residual_metrics = router.optimize_residual(
                h_current=h_residual,
                current_task_id=task_name,
            )

        should_eval = ((task_idx + 1) % eval_every == 0) or (task_idx + 1 == len(task_order))
        item: dict[str, Any] = {
            "round": task_idx,
            "task_id": task_idx,
            "task_name": task_name,
            "seen_count": task_idx + 1,
            "signature_samples": int(len(h_signature)),
            "residual_samples": int(len(h_residual)),
            "signature_components": len(getattr(sig, "components", [])),
            "residual": residual_metrics,
            "eval_split": args.eval_split if should_eval else "",
        }
        if should_eval:
            seen_tasks = task_order[: task_idx + 1]
            eval_metrics = evaluate_seen_tasks(
                router=router,
                embedding_dir=args.embedding_dir,
                seen_tasks=seen_tasks,
                split=args.eval_split,
                batch_size=args.route_batch_size,
            )
            item["eval"] = eval_metrics
            print(
                f"[ROUND {task_idx}] {task_name}: "
                f"micro={eval_metrics['micro_accuracy'] * 100:.2f}, "
                f"macro={eval_metrics['macro_accuracy'] * 100:.2f}, "
                f"n={eval_metrics['total']}"
            )
            for t_name, t_info in eval_metrics["per_task"].items():
                print(f"    └─ {t_name}: acc={t_info['accuracy'] * 100:.2f}% ({t_info['correct']}/{t_info['total']})")
        else:
            item["eval"] = {}
            print(
                f"[ROUND {task_idx}] {task_name}: "
                f"skip eval (eval_every_tasks={eval_every})"
            )
        rounds.append(item)
        if args.save_round_routers:
            router.save(str(args.output_dir / f"router_round_{task_idx}" / "sepia_router"))

    write_outputs(args.output_dir, args, task_order, rounds)
    if args.save_router:
        router.save(str(args.output_dir / "router"))
    print(f"[DONE] wrote routing results to {args.output_dir}")
    final_eval = rounds[-1].get("eval", {}) if rounds else {}
    if not final_eval:
        raise RuntimeError("final router round has no evaluation metrics")
    ready = {
        "output_dir": str(args.output_dir),
        "router_type": args.router_type,
        "router_mode": args.router_mode,
        "K_cap": int(args.srt_K_components),
        "partition_mode": args.partition_mode,
        "seed": int(args.seed),
        "K_t_by_task": {
            str(item["task_name"]): int(item["signature_components"])
            for item in rounds
        },
        "micro_accuracy": float(final_eval["micro_accuracy"]),
        "macro_accuracy": float(final_eval["macro_accuracy"]),
        "correct": int(final_eval["correct"]),
        "total": int(final_eval["total"]),
    }
    print("[routing-ready] ===== READY-TO-COPY =====")
    print(json.dumps(ready, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
