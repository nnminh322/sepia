"""Embedding-cache loading + the routing report, for SigRoute diagnostics.

Both helpers were defined in the root script ``analyze_routing.py``.  Three
modules under ``src/`` imported them from there, which is an inverted
dependency: a package importing a top-level script, only ever resolvable
because each importer patched ``sys.path`` first.  The definitions therefore
live here now; ``analyze_routing.py`` stays at the repository root and
re-exports both names verbatim, so every existing caller, CLI invocation and
notebook cell behaves exactly as before.

  * ``routing_report(router, emb_by_task, task_order)`` -- overall/per-task
    routing accuracy, the true-task x routed-task confusion matrix, and the
    arrival-ordered split of misroute mass into the reclaimable LOWER triangle
    (old query -> newer expert) vs the irreducible UPPER triangle.
  * ``_load_embeddings(emb_dir, tasks, split)`` -- strict per-split loader.  It
    never falls back to ``train.npz`` (that would turn a held-out probe into an
    in-sample diagnostic while keeping a ``test`` label) and it rejects Git-LFS
    pointer files instead of reading them as an NPZ payload.
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np


def routing_report(router, emb_by_task: Dict[str, np.ndarray], task_order: List[str]) -> dict:
    """Route each task's embeddings and summarize accuracy + directional misroute.

    router must expose ``route(H) -> (pred_task_ids, posteriors)``.
    emb_by_task maps task_id -> (n_i, d) embeddings. task_order is the arrival order
    (index = expert slot); every requested task must be present.
    """
    order = [str(t) for t in task_order if str(t) in emb_by_task]
    if len(order) != len(task_order):
        missing = [str(t) for t in task_order if str(t) not in emb_by_task]
        raise ValueError(f"Missing embeddings for requested tasks: {missing}")
    idx_of = {t: i for i, t in enumerate(order)}
    T = len(order)
    conf = np.zeros((T, T), dtype=np.int64)          # conf[true, routed]
    per_task = {}
    total, correct = 0, 0
    for t in order:
        H = np.asarray(emb_by_task[t], dtype=np.float32)
        if H.ndim == 1:
            H = H.reshape(1, -1)
        preds, _ = router.route(H)
        preds = [str(p) for p in np.asarray(preds).tolist()]
        unknown = sorted({p for p in preds if p not in idx_of})
        if unknown:
            raise ValueError(f"Router emitted task IDs outside the scored order: {unknown}")
        n = len(preds)
        c = sum(1 for p in preds if p == t)
        per_task[t] = {"n": n, "acc": (c / n if n else 0.0)}
        total += n
        correct += c
        it = idx_of[t]
        for p in preds:
            conf[it, idx_of[p]] += 1
    # Directional misroute mass (fraction of ALL routed queries).
    lower = upper = mis = 0
    for i in range(T):        # true task index (arrival)
        for j in range(T):    # routed task index (arrival)
            if i == j:
                continue
            m = int(conf[i, j])
            mis += m
            # query of task i routed to expert j:
            #   j < i  -> query of a NEWER task lands on an OLDER frozen expert  (upper, irreducible)
            #   j > i  -> query of an OLDER task lands on a NEWER trainable expert (lower, reclaimable)
            if j > i:
                lower += m
            else:
                upper += m
    denom = max(total, 1)
    if int(conf.sum()) != total:
        raise AssertionError(f"Confusion total {int(conf.sum())} != routed total {total}")
    return {
        "task_order": order,
        "overall_routing_acc": correct / denom,
        "n_total": total,
        "per_task": per_task,
        "confusion": conf.tolist(),
        "misroute_total": mis,
        "misroute_rate": mis / denom,
        "reclaimable_lower_frac": lower / denom,   # E6/E8: reclaimable share of all queries
        "irreducible_upper_frac": upper / denom,
        "reclaimable_of_misroutes": (lower / mis) if mis else 0.0,
    }


def _load_embeddings(emb_dir: str, tasks: List[str], split: str) -> Dict[str, np.ndarray]:
    """Load exactly the requested split for every task.

    Never fall back to ``train.npz``: doing so turns a held-out routing probe
    into an in-sample fit diagnostic while retaining a misleading ``test`` CLI
    label.  Missing files are therefore a hard error.
    """

    out: Dict[str, np.ndarray] = {}
    missing: List[str] = []
    dimension: int | None = None
    for t in tasks:
        path = os.path.join(emb_dir, t, f"{split}.npz")
        if not os.path.isfile(path):
            missing.append(path)
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                if "embeddings" not in data.files:
                    raise ValueError(f"Embedding cache has no 'embeddings' array: {path}")
                embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        except ValueError as exc:
            with open(path, "rb") as stream:
                first_line = stream.readline(256)
            if first_line.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(
                    f"Embedding cache is only a Git LFS pointer, not an NPZ payload: {path}. "
                    "Fetch/copy the real artifact before scoring."
                ) from exc
            raise
        if embeddings.ndim != 2 or len(embeddings) == 0:
            raise ValueError(
                f"Expected non-empty rank-2 embeddings in {path}, got {embeddings.shape}"
            )
        if not np.isfinite(embeddings).all():
            raise ValueError(f"Non-finite embeddings found in {path}")
        if dimension is None:
            dimension = int(embeddings.shape[1])
        elif embeddings.shape[1] != dimension:
            raise ValueError(
                f"Embedding dimension mismatch in {path}: {embeddings.shape[1]} != {dimension}"
            )
        out[t] = embeddings

    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:5])
        remainder = f"\n  ... and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"Missing {split}.npz for {len(missing)}/{len(tasks)} requested tasks.\n"
            f"{preview}{remainder}\n"
            "No train-split fallback is allowed. Extract the requested split first, e.g. "
            "src/sigroute/embeddings/extract_t5.py --splits test."
        )
    return out
