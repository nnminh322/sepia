"""Per-task LoRA expert bank -- §3.4 (Eq. 9-11, main.tex L362-454) + App §A.4.

Moved VERBATIM out of the former ``src/adapters/t5_sepia_model.py``:
``RoutingState``, ``MultiExpertLoRALinear``, ``iter_lora_layers``,
``add_task_expert``, ``set_current_trainable``, ``save_current_expert``,
``load_previous_expert``, ``set_routing_weights``, ``one_hot_routing``.

The §3.1 backbone half of that file (``_is_t5_attention``, ``inject_lora``,
``attach_frozen_encoder``, ``frozen_embed``, ``build_sepia_t5``, plus the
``T5Attention`` import guard its ``_is_t5_attention`` is the sole consumer of --
§2.0 rule 3) now lives in ``src/sigroute/backbone/t5.py``.  Callers import
whichever half they use; the import direction ``backbone/t5 -> expert/bank`` is
one-way, and backbone/t5.py takes only the two names its own code reads.

This module deliberately does NOT import ``transformers``.  The bank is pure
``torch.nn``; only the backbone half needs ``T5ForConditionalGeneration`` /
``T5EncoderModel``.  ``tests/test_directed_reclaimability.py`` depends on that
separation being real -- it loads ``src/sigroute/trainer/seq2seq.py`` with
``transformers`` stubbed out, which only works while the expert-side code is
transformers-free.

The per-sample weighted expert mixture is:

    out = base(x) + Σ_t  w[:, t] · (drop(x) · A_tᵀ · B_tᵀ) · scaling

where ``w`` is a **per-sample one-hot** routing tensor of shape ``(B, n_experts)``:

  * training  → ``w = None`` ⇒ current expert only (every sample is the current task);
  * inference → ``w`` from the SigRoute router (each sample uses its predicted task's
    expert). Previous experts are frozen and evaluated under ``no_grad`` (memory).

Expert ``t`` (0-indexed by **task-order position**) is the LoRA trained on task ``t``;
the last-added expert is the *current* (trainable) one, all earlier ones are frozen.
"""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Routing state shared by every LoRA wrapper in a model
# ─────────────────────────────────────────────────────────────────────────────
class RoutingState:
    """Mutable holder for the current routing weights, shared by reference.

    ``weights`` is either ``None`` (⇒ current expert only) or a float tensor of
    shape ``(B, n_experts)`` giving each sample's per-expert weight (one-hot in the
    SigRoute hard-routing setting).
    """

    __slots__ = ("weights",)

    def __init__(self) -> None:
        self.weights: Optional[torch.Tensor] = None


# ─────────────────────────────────────────────────────────────────────────────
# Multi-expert LoRA wrapper around a frozen nn.Linear (T5 q / v projection)
# ─────────────────────────────────────────────────────────────────────────────
class MultiExpertLoRALinear(nn.Module):
    """Wrap a frozen ``nn.Linear`` (bias-free T5 q/v) with per-task LoRA experts."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int,
        lora_alpha: float,
        lora_dropout: float,
        routing_state: RoutingState,
    ) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.scaling = float(lora_alpha) / float(r)
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout and lora_dropout > 0 else nn.Identity()
        self.routing_state = routing_state
        # One (A, B) pair per task; index = task-order position. Last = current.
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()

    # -- expert management ----------------------------------------------------
    def add_expert(self) -> None:
        """Append a fresh expert (A kaiming, B zero — so initial ΔW = 0)."""
        A = nn.Parameter(torch.zeros(self.r, self.in_features))
        B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        nn.init.zeros_(B)
        self.lora_A.append(A)
        self.lora_B.append(B)

    @property
    def n_experts(self) -> int:
        return len(self.lora_A)

    def set_trainable(self, current_only: bool = True) -> None:
        """Make only the last (current) expert trainable; freeze all earlier ones."""
        n = self.n_experts
        for t in range(n):
            trainable = (t == n - 1) if current_only else True
            self.lora_A[t].requires_grad = trainable
            self.lora_B[t].requires_grad = trainable

    # -- forward --------------------------------------------------------------
    def _expert_out(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        # x: (..., in) → (..., out).  A: (r, in)  B: (out, r)
        return (self.lora_dropout(x) @ self.lora_A[idx].t() @ self.lora_B[idx].t()) * self.scaling

    def _bcast(self, w_col: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # (B,) → (B, 1, ..., 1) broadcastable over x's (B, L, [..]) layout.
        return w_col.to(x.dtype).view(w_col.shape[0], *([1] * (x.dim() - 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        n = self.n_experts
        if n == 0:
            return out

        w = self.routing_state.weights
        cur = n - 1  # current/trainable expert = last added

        if w is None:
            # Training default: every sample is the current task → current expert, full weight.
            return out + self._expert_out(x, cur)

        # Inference: per-sample weighted mixture. Handle beam expansion where the
        # decoder batch is B*num_beams while ``w`` was set at batch B.
        if w.shape[0] != x.shape[0] and x.shape[0] % w.shape[0] == 0:
            w = w.repeat_interleave(x.shape[0] // w.shape[0], dim=0)
        w = w.to(x.device)

        # Current expert carries gradient (matters for in-training generation eval).
        out = out + self._expert_out(x, cur) * self._bcast(w[:, cur], x)
        if n > 1:
            # Previous experts are frozen → evaluate under no_grad to avoid stashing
            # O(n_prev) activations (mirrors agg_lora_states).
            with torch.no_grad():
                for t in range(n - 1):
                    col = w[:, t]
                    if torch.count_nonzero(col) == 0:
                        continue  # no sample routes to this expert
                    out = out + self._expert_out(x, t) * self._bcast(col, x)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Expert-bank management (called once per task by the trainers)
# ─────────────────────────────────────────────────────────────────────────────
def iter_lora_layers(model: nn.Module) -> Iterator[Tuple[str, MultiExpertLoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, MultiExpertLoRALinear):
            yield name, module


def add_task_expert(model: nn.Module) -> None:
    """Append one fresh expert to every LoRA layer (call once per task)."""
    for _, layer in iter_lora_layers(model):
        layer.add_expert()


def set_current_trainable(model: nn.Module) -> int:
    """Make only the current (last) expert trainable everywhere. Returns #trainable params."""
    n_params = 0
    for _, layer in iter_lora_layers(model):
        layer.set_trainable(current_only=True)
    for _, layer in iter_lora_layers(model):
        for p in (*layer.lora_A.parameters(), *layer.lora_B.parameters()):
            if p.requires_grad:
                n_params += p.numel()
    return n_params


def save_current_expert(model: nn.Module) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Collect the current (last) expert's A and B, keyed by LoRA-layer name."""
    a_dict: Dict[str, torch.Tensor] = {}
    b_dict: Dict[str, torch.Tensor] = {}
    for name, layer in iter_lora_layers(model):
        idx = layer.n_experts - 1
        a_dict[name] = layer.lora_A[idx].detach().cpu().clone()
        b_dict[name] = layer.lora_B[idx].detach().cpu().clone()
    return a_dict, b_dict


def load_previous_expert(
    model: nn.Module,
    a_dict: Dict[str, torch.Tensor],
    b_dict: Dict[str, torch.Tensor],
) -> None:
    """Append a frozen expert to every layer, initialised from saved A/B dicts."""
    device = next(model.parameters()).device
    for name, layer in iter_lora_layers(model):
        layer.add_expert()
        idx = layer.n_experts - 1
        with torch.no_grad():
            layer.lora_A[idx].copy_(a_dict[name].to(device))
            layer.lora_B[idx].copy_(b_dict[name].to(device))
        layer.lora_A[idx].requires_grad = False
        layer.lora_B[idx].requires_grad = False


# ─────────────────────────────────────────────────────────────────────────────
# Routing-weight plumbing
# ─────────────────────────────────────────────────────────────────────────────
def set_routing_weights(model: nn.Module, weights: Optional[torch.Tensor]) -> None:
    """Set per-sample routing weights (``None`` ⇒ current expert only)."""
    model.routing_state.weights = weights


def one_hot_routing(task_indices: List[int], n_experts: int, device, dtype=torch.float32) -> torch.Tensor:
    """Build a (B, n_experts) one-hot routing tensor from per-sample task-order indices."""
    w = torch.zeros(len(task_indices), n_experts, device=device, dtype=dtype)
    for b, t in enumerate(task_indices):
        if 0 <= t < n_experts:
            w[b, t] = 1.0
    return w
