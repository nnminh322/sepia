"""Teacher forward passes for Directed Reclaimability (§3.4.2).

Moved VERBATIM from ``src/core/directed_reclaimability.py``:425/:434/:472/:485
(Đợt 7, REFACTOR_PLAN §2.1c).  All four are free functions, so §2.0 rule 2
permits the move.

⚠️  ``torch`` IS IMPORTED FROM ``directed_teacher``, NOT FROM ``torch`` -- READ
    BEFORE "FIXING" IT.
    ``directed_teacher.py`` binds ``torch = None`` when the import fails, and
    ``teacher_logits_via_srt_teacher_weights`` below tests ``torch is None`` and
    returns ``None`` on that branch.  A plain ``import torch`` here would (a) make
    that branch unreachable and (b) make this module unimportable wherever the
    old module imported fine, i.e. it would change behaviour -- forbidden by R1.
    The guard itself cannot be duplicated here either: it is a module-level
    ``ast.Try`` and ``verify/ast_equiv.py --check-new-module-body`` (L4/R-23)
    forbids a brand-new module from executing non-literal statements at import.
    So the guard stays in ``directed_teacher.py`` (§2.0 rule 3: ONE guard) and
    this module imports the binding.  ``tests/test_expert_split_pins.py`` pins
    ``teacher_forward.torch is directed_teacher.torch``.

⛔  R-5 / §3.4b: the attribute names read by string below are load-bearing and
    every one of them has a silent default --
    ``routing_state``:428, ``n_experts``:429, ``srt_task_id_to_idx``:502,
    ``previous_prompts_keys``:503, ``srt_teacher_weights``:516.  A rename that
    misses one of these does not raise: the teacher forward just returns the base
    model's logits and DR quietly degrades to nothing.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np

from src.sigroute.expert.directed_teacher import torch


# ─────────────────────────────────────────────────────────────────────────────
# Teacher forward via the T5 routing-state one-hot mechanism (no new forward path)
# ─────────────────────────────────────────────────────────────────────────────
def find_routing_state_and_experts(model) -> Tuple[Optional[object], int]:
    """Locate the shared RoutingState and expert count for a MultiExpertLoRA model."""
    for module in model.modules():
        rs = getattr(module, "routing_state", None)
        if rs is not None and hasattr(module, "n_experts"):
            return rs, int(module.n_experts)
    return None, 0


def teacher_logits_via_routing_state(
    forward_logits_fn: Callable[..., Tuple["torch.Tensor", object]],
    model,
    inputs: dict,
    teacher_slot: "torch.Tensor",
    routing_state,
    n_experts: int,
) -> Optional["torch.Tensor"]:
    """Run a no-grad forward where each sample uses its assigned frozen expert u*.

    Builds a per-sample one-hot ``routing_state.weights`` (B, n_experts) and calls
    the caller's ``forward_logits_fn(model, inputs)``. The T5 MultiExpertLoRALinear
    then adds only expert ``teacher_slot[i]`` for sample i (previous experts are
    already evaluated under no_grad). Samples with slot < 0 get an all-zero row
    (base model only); their outputs are ignored by the gate downstream.
    """
    if routing_state is None or n_experts <= 0:
        return None
    B = teacher_slot.shape[0]
    prev = routing_state.weights
    onehot = torch.zeros(B, n_experts, dtype=torch.float32)
    valid = teacher_slot >= 0
    if valid.any():
        idx = teacher_slot.clamp_min(0).cpu()
        rows = torch.arange(B)[valid.cpu()]
        onehot[rows, idx[valid.cpu()]] = 1.0
    try:
        routing_state.weights = onehot
        with torch.no_grad():
            logits, _ = forward_logits_fn(model, inputs)
        return logits
    finally:
        routing_state.weights = prev


# ─────────────────────────────────────────────────────────────────────────────
# Teacher forward for the LLaMA multi-expert LoRA (key_attention_weights one-hot)
# ─────────────────────────────────────────────────────────────────────────────
def find_srt_routing_module(model):
    """Locate the LlamaModel that owns the SigRoute key-attention routing.

    That module builds ``key_attention_weights`` (B, n_slots, 1) per forward and
    maps task ids to slots via ``srt_task_id_to_idx`` (slot 0 = current expert,
    slot k = previous expert k).
    """
    for module in model.modules():
        if hasattr(module, "srt_task_id_to_idx") and hasattr(module, "key_attention_weights"):
            return module
    return None


def teacher_logits_via_srt_teacher_weights(
    forward_logits_fn: Callable[..., Tuple["torch.Tensor", object]],
    model,
    inputs: dict,
    teacher_slot: np.ndarray,
    task_order: List[str],
    routing_module,
) -> Optional["torch.Tensor"]:
    """No-grad forward where each sample uses its assigned frozen expert u*.

    Sets a per-sample one-hot ``routing_module.srt_teacher_weights`` of shape
    (B, n_slots, 1); the LLaMA attention then aggregates only expert u* for sample
    i. ``teacher_slot[i]`` is the ARRIVAL index of u* (>= 0), or -1 (no teacher →
    all-zero row = base model only; ignored by the gate downstream).
    """
    if routing_module is None or torch is None:
        return None
    id_to_slot = dict(getattr(routing_module, "srt_task_id_to_idx", {}) or {})
    ppk = getattr(routing_module, "previous_prompts_keys", None)
    n_prev = int(ppk.shape[0]) if ppk is not None else (len(id_to_slot) - 1 if id_to_slot else 0)
    n_slots = max(1, 1 + n_prev)
    B = int(np.asarray(teacher_slot).shape[0])
    onehot = torch.zeros(B, n_slots, 1, dtype=torch.float32)
    for i in range(B):
        arr = int(teacher_slot[i])
        if arr < 0:
            continue
        tid = str(task_order[arr]) if arr < len(task_order) else None
        slot = id_to_slot.get(tid, arr + 1)  # fallback: previous expert = arrival+1
        slot = max(0, min(int(slot), n_slots - 1))
        onehot[i, slot, 0] = 1.0
    prev = getattr(routing_module, "srt_teacher_weights", None)
    try:
        routing_module.srt_teacher_weights = onehot
        with torch.no_grad():
            logits, _ = forward_logits_fn(model, inputs)
        return logits
    finally:
        routing_module.srt_teacher_weights = prev
