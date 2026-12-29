"""
GQA-capable LLaMA attention for LLaMA-3 (and any GQA model) — ADD-ON, edits nothing.

The base fork ``src/sigroute/backbone/llama.py`` builds k/v projections as
``num_attention_heads * head_dim`` (full MHA) and hardcodes RoPE ``base=10000``.
LLaMA-3-8B uses Grouped-Query Attention (``num_key_value_heads=8`` < ``num_attention_heads=32``)
and ``rope_theta=500000``, so the base fork (a) fails to load LLaMA-3 k/v weights (shape
mismatch) and (b) uses the wrong rotary frequency.

``LlamaAttentionGQA`` subclasses the base attention and fixes both. It is **fully
backward-compatible**: for LLaMA-2 (``num_key_value_heads == num_attention_heads`` and
``rope_theta == 10000``) it is numerically identical to the base attention — so existing
LLaMA-2 runs are unchanged even if this class is used.

Activate by rebinding the module global *before the model is built* (the fork's
``LlamaDecoderLayer.__init__`` looks ``LlamaAttention`` up in ``backbone.llama``'s
namespace at call time)::

    import src.sigroute.backbone.llama as lg, src.sigroute.backbone.llama3 as lg3
    lg.LlamaAttention = lg3.LlamaAttentionGQA

See ``sitecustomize.py`` (activated by ``run_sepia_trace_llama3_cl.sh`` via
``SEPIA_USE_GQA=1``) for the runner wiring — it fires at python startup, so the patch
applies even inside deepspeed-spawned training workers.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

import src.sigroute.backbone.llama as base
from src.sigroute.backbone.llama import LoRALayer, LlamaRotaryEmbedding, apply_rotary_pos_emb


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """(b, n_kv, s, d) → (b, n_kv*n_rep, s, d): expand KV heads to query heads (GQA).

    No-op when ``n_rep == 1`` (i.e. MHA / LLaMA-2), so behavior is unchanged there.
    """
    if n_rep == 1:
        return hidden_states
    b, n_kv, s, d = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(b, n_kv, n_rep, s, d)
        .reshape(b, n_kv * n_rep, s, d)
    )


class LlamaAttentionGQA(base.LlamaAttention):
    """LlamaAttention + Grouped-Query Attention + config-driven RoPE theta.

    Subclasses the base attention so existing ``isinstance(m, LlamaAttention)`` checks
    (geometry feature extraction, LoRA collection) still match. Inherits
    ``get_chunk`` / ``get_matrix3`` / ``_shape``; overrides only ``__init__`` and ``forward``.
    """

    _rope_banner_shown = False  # one-shot [GQA-ROPE] proof line (see __init__)

    def __init__(self, config, prompt_config):
        nn.Module.__init__(self)  # skip base.__init__ (it builds MHA-sized k/v)
        self.config = config
        self.prompt_config = prompt_config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", None) or (self.hidden_size // self.num_heads)
        self.num_key_value_heads = getattr(config, "num_key_value_heads", None) or self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        # CRITICAL: transformers 5.0 moved rope_theta into config.rope_parameters /
        # config.rope_scaling (a dict); only older versions expose config.rope_theta.
        # A naive getattr(config,"rope_theta") returns None on 5.0 → silently falls back
        # to 10000, which CORRUPTS LLaMA-3 (needs 500000). It only "works" for LLaMA-2
        # because 10000 happens to be LLaMA-2's theta. Read every location.
        _rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None)
        rope_theta = float(
            (_rope.get("rope_theta") if isinstance(_rope, dict) else None)
            or getattr(config, "rope_theta", None)
            or 10000.0
        )

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        lr, la, ld = prompt_config["lora_r"], prompt_config["lora_alpha"], prompt_config["lora_dropout"]

        # q gets full heads + LoRA; k/v get KV heads; LoRA only on q and v (matches base).
        self.q_proj = nn.Linear(self.hidden_size, q_dim, bias=False)
        self.lora_q = LoRALayer(self.hidden_size, q_dim, r=lr, lora_alpha=la, lora_dropout=ld)
        self.k_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.lora_v = LoRALayer(self.hidden_size, kv_dim, r=lr, lora_alpha=la, lora_dropout=ld)
        self.o_proj = nn.Linear(q_dim, self.hidden_size, bias=False)
        self.rotary_emb = LlamaRotaryEmbedding(
            self.head_dim, max_position_embeddings=self.max_position_embeddings, base=rope_theta
        )
        # One-shot proof the correct rope_theta was resolved (LLaMA-3 must show 500000;
        # if this prints 10000 on a Llama-3 model, the config-read fix is not in effect).
        if not LlamaAttentionGQA._rope_banner_shown:
            print(f"[GQA-ROPE] rope_theta={rope_theta:.0f}  head_dim={self.head_dim}  "
                  f"kv_heads={self.num_key_value_heads}/{self.num_heads}", flush=True)
            LlamaAttentionGQA._rope_banner_shown = True

        self.previous_lora_weights_q, self.previous_lora_weights_v = None, None
        if prompt_config["previous_lora_path"] is not None:
            with torch.no_grad():
                self.previous_lora_weights_q = nn.ModuleList(
                    [LoRALayer(self.hidden_size, q_dim, r=lr, lora_alpha=la, lora_dropout=ld)
                     for _ in range(prompt_config["task_id"])]
                )
                self.previous_lora_weights_v = nn.ModuleList(
                    [LoRALayer(self.hidden_size, kv_dim, r=lr, lora_alpha=la, lora_dropout=ld)
                     for _ in range(prompt_config["task_id"])]
                )

        # geometry-feature buffers (used by inherited get_chunk / get_matrix3)
        self.get_feature = False
        self.stage = 0
        self.matrix = torch.zeros(self.hidden_size, self.hidden_size)
        self.n_matrix = 0

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        key_attention_weights=None,
    ):
        bsz, q_len, _ = hidden_states.size()
        nh, nkv, hd = self.num_heads, self.num_key_value_heads, self.head_dim

        def agg_lora_states(hidden_states, lora_layer, pre_lora_layer, kaw):
            w_cur = kaw[:, 0:1, :]
            cur = lora_layer(hidden_states) * w_cur
            if pre_lora_layer is not None:
                with torch.no_grad():
                    prev = torch.zeros_like(cur)
                    for idx, pre_lora in enumerate(pre_lora_layer):
                        w_prev = kaw[:, idx + 1:idx + 2, :]
                        if not torch.any(w_prev != 0):
                            continue
                        prev = prev + pre_lora(hidden_states) * w_prev
                return cur + prev
            return cur

        if self.get_feature:
            self.get_matrix3(hidden_states)

        # query: full heads (+ LoRA, with per-task routing)
        if key_attention_weights is not None:
            q = self.q_proj(hidden_states) + agg_lora_states(
                hidden_states, self.lora_q, self.previous_lora_weights_q, key_attention_weights)
        else:
            q = self.q_proj(hidden_states) + self.lora_q(hidden_states)
        query_states = q.view(bsz, q_len, nh, hd).transpose(1, 2)

        # key: KV heads (no LoRA, matches base)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, nkv, hd).transpose(1, 2)

        # value: KV heads (+ LoRA)
        if key_attention_weights is not None:
            v = self.v_proj(hidden_states) + agg_lora_states(
                hidden_states, self.lora_v, self.previous_lora_weights_v, key_attention_weights)
        else:
            v = self.v_proj(hidden_states) + self.lora_v(hidden_states)
        value_states = v.view(bsz, q_len, nkv, hd).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        past_key_value = (key_states, value_states) if use_cache else None

        # GQA: expand KV heads to query heads (no-op when groups == 1 → LLaMA-2 unchanged)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(hd)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
            attn_weights = torch.max(
                attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            )
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0, posinf=0.0, neginf=0.0)
        attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, nh * hd)
        attn_output = self.o_proj(attn_output)
        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights, past_key_value
