#!/usr/bin/env bash
# =============================================================================
# LLaMA-3 (GQA) entry point.
#
# Runs the EXISTING LLaMA pipeline (run_sepia_trace_llama_cl.sh) completely
# unchanged, but activates a GQA-capable LlamaAttention (num_key_value_heads +
# config rope_theta) via sitecustomize.py so LLaMA-3-8B loads/trains correctly.
#
# Why sitecustomize (not a $PYTHON_BIN shim): the pipeline launches training with
# `deepspeed --num_gpus=N run_…py`, and deepspeed spawns its own python workers,
# bypassing $PYTHON_BIN. sitecustomize.py is auto-imported at the startup of EVERY
# python (including those deepspeed workers, which inherit env + PYTHONPATH), so the
# GQA patch is applied before the model is ever built.
#
# Additive: NO existing file is edited. LLaMA-2 (7B/13B) runs are unaffected — the
# patch is gated on SEPIA_USE_GQA, and the GQA attention is byte-identical to the
# base when num_kv_heads == num_heads.
#
# Usage (same flags as run_sepia_trace_llama_cl.sh):
#   bash scripts/run_sepia_trace_llama3_cl.sh \
#     --order superni_order1 \
#     --model <path-to-llama-3-8b> \
#     --data_dir <data/CL_Benchmark/SuperNI> \
#     --config configs/superni_llama_defaults.env \
#     --num_gpus 1 --run_name llama3_superni_order1
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Activate the GQA patch in every python started from here on (incl. deepspeed
# workers, which inherit these). PYTHONPATH makes sitecustomize.py + `src` findable
# at interpreter startup.
export SEPIA_USE_GQA=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# LLaMA-3 tokenizer: use the fast (tiktoken) tokenizer + make the appended eos
# string map to its real id. LLaMA-2 base shell never sets this → unchanged.
export SEPIA_TOKENIZER_USE_FAST=1
# NOTE: do NOT prepend BOS. The GainLoRA baseline (origin_gainlora/src/cl_collator.py)
# tokenizes with add_special_tokens=False and adds ONLY eos — no BOS — for BOTH LLaMA-2
# and LLaMA-3, and still gets 8B>7B. The real LLaMA-3 fix was rope_theta (=500000), not
# BOS. Adding BOS here would DIVERGE from the baseline (unfair). SEPIA_PREPEND_BOS stays
# unset (collator default = no BOS = matches gainlora + matches the LLaMA-2 run).

exec "${SCRIPT_DIR}/run_sepia_trace_llama_cl.sh" "$@"
