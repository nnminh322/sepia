"""
Clean, self-contained SigRoute T5 backbone.

Stock ``transformers.T5ForConditionalGeneration`` (no fork, no PEFT) with a small
per-task multi-expert LoRA injected into the attention ``q`` and ``v`` projections
(the only LoRA sites SigRoute adapts).

The per-sample weighted expert mixture is:

    out = base(x) + Σ_t  w[:, t] · (drop(x) · A_tᵀ · B_tᵀ) · scaling

where ``w`` is a **per-sample one-hot** routing tensor of shape ``(B, n_experts)``:

  * training  → ``w = None`` ⇒ current expert only (every sample is the current task);
  * inference → ``w`` from the SigRoute router (each sample uses its predicted task's
    expert). Previous experts are frozen and evaluated under ``no_grad`` (memory).

Expert ``t`` (0-indexed by **task-order position**) is the LoRA trained on task ``t``;
the last-added expert is the *current* (trainable) one, all earlier ones are frozen.

A separate **frozen** ``T5EncoderModel`` provides the mean-pooled embeddings used for
routing and the geometry-guided loss (same frozen space as the router signatures).
"""
# This file owns the §3.1 backbone half: _is_t5_attention, inject_lora,
# attach_frozen_encoder, frozen_embed, build_sepia_t5, plus the `T5Attention`
# import guard, which travels WITH _is_t5_attention (§2.0 rule 3: a try/except
# stays beside its only consumer).
#
# The expert bank half -- RoutingState, MultiExpertLoRALinear, iter_lora_layers,
# add_task_expert, set_current_trainable, save_current_expert,
# load_previous_expert, set_routing_weights, one_hot_routing -- lives in
# src/sigroute/expert/bank.py.  Only the two names this file's own code reads are
# imported below.  Until wave 2A the whole bank was re-exported here, because
# src/adapters/t5_sepia_model.py fanned both halves out to callers under a single
# `M` alias; that shim is gone and every caller now imports the half it uses.

from __future__ import annotations

import torch
import torch.nn as nn

from transformers import T5EncoderModel, T5ForConditionalGeneration

try:  # stock attention class (used only for isinstance-based injection)
    from transformers.models.t5.modeling_t5 import T5Attention
except Exception:  # pragma: no cover - import path guard for future versions
    T5Attention = None


from src.sigroute.expert.bank import MultiExpertLoRALinear, RoutingState


# ─────────────────────────────────────────────────────────────────────────────
# Injection + model assembly
# ─────────────────────────────────────────────────────────────────────────────
def _is_t5_attention(module: nn.Module) -> bool:
    if T5Attention is not None and isinstance(module, T5Attention):
        return True
    # Duck-typing fallback: a module exposing the four bias-free q/k/v/o linears.
    return all(isinstance(getattr(module, n, None), nn.Linear) for n in ("q", "k", "v", "o"))


def inject_lora(
    model: nn.Module,
    routing_state: RoutingState,
    lora_r: int,
    lora_alpha: float,
    lora_dropout: float,
) -> int:
    """Replace every T5 attention ``q`` and ``v`` with a MultiExpertLoRALinear. Returns count."""
    n_wrapped = 0
    for module in model.modules():
        if not _is_t5_attention(module):
            continue
        for proj in ("q", "v"):
            base = getattr(module, proj)
            if isinstance(base, MultiExpertLoRALinear):
                continue
            setattr(
                module,
                proj,
                MultiExpertLoRALinear(base, lora_r, lora_alpha, lora_dropout, routing_state),
            )
            n_wrapped += 1
    return n_wrapped


# ─────────────────────────────────────────────────────────────────────────────
# Frozen encoder for routing / geometry embeddings (mean-pool)
# ─────────────────────────────────────────────────────────────────────────────
def attach_frozen_encoder(model: nn.Module, model_path: str, torch_dtype=None) -> None:
    """Attach a frozen ``T5EncoderModel`` copy used for embedding extraction."""
    enc = T5EncoderModel.from_pretrained(model_path, torch_dtype=torch_dtype)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    model.frozen_encoder = enc


@torch.no_grad()
def frozen_embed(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pooled frozen-encoder embedding of a batch → ``(B, d)`` on the input device."""
    enc = model.frozen_encoder
    enc.eval()  # keep frozen encoder in eval even if model.train() flipped it (no dropout)
    enc_device = next(enc.parameters()).device
    out = enc(input_ids=input_ids.to(enc_device), attention_mask=attention_mask.to(enc_device))
    hidden = out.last_hidden_state
    mask = attention_mask.to(enc_device).unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return pooled.to(input_ids.device)


# ─────────────────────────────────────────────────────────────────────────────
# One-call builder
# ─────────────────────────────────────────────────────────────────────────────
def build_sepia_t5(
    model_path: str,
    lora_r: int,
    lora_alpha: float,
    lora_dropout: float,
    cur_task_id: int,
    torch_dtype=None,
    attach_encoder: bool = True,
):
    """Build a SigRoute T5 with frozen backbone + LoRA layers (no experts yet).

    The caller then loads ``cur_task_id`` previous experts via
    :func:`load_previous_expert`, appends the current one via
    :func:`add_task_expert`, and calls :func:`set_current_trainable`.

    Returns ``(model, routing_state)``.
    """
    model = T5ForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch_dtype)
    for p in model.parameters():
        p.requires_grad = False  # freeze the whole backbone; only LoRA experts train

    routing_state = RoutingState()
    model.routing_state = routing_state
    n_wrapped = inject_lora(model, routing_state, lora_r, lora_alpha, lora_dropout)
    print(f"[T5-SIGROUTE] injected MultiExpertLoRALinear into {n_wrapped} q/v projections "
          f"(r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout})")

    if attach_encoder:
        attach_frozen_encoder(model, model_path, torch_dtype=torch_dtype)
        print(f"[T5-SIGROUTE] attached frozen T5EncoderModel from {model_path}")

    return model, routing_state
