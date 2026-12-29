#!/usr/bin/env bash
# =============================================================================
# LLaMA-3 (GQA) PURE-EVAL entry point.
#
# Same as run_sepia_trace_llama_eval.sh, but activates GQA + BOS + fast tokenizer
# (via sitecustomize.py) so the eval builds the SAME model the LLaMA-3 training
# wrapper built. Without these the eval shell builds an MHA model (k/v 4096) and
# fails to load the LLaMA-3 GQA checkpoint (k/v 1024) — and would drop the <bos>
# the experts were trained with.
#
# Mirrors run_sepia_trace_llama3_cl.sh (the training wrapper). Additive: edits
# nothing; LLaMA-2 eval keeps using run_sepia_trace_llama_eval.sh directly.
#
# Usage (same flags as run_sepia_trace_llama_eval.sh):
#   bash scripts/run_sepia_trace_llama3_eval.sh \
#     --order superni_order1 \
#     --config configs/superni_llama3_defaults.env \
#     --data_dir <.../CL_Benchmark/SuperNI> \
#     --model <llama-3-8b> --num_gpus 1 \
#     --run_name llama3_superni_order1_turn1
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Match the LLaMA-3 TRAINING env so the eval model == the trained model.
# (No SEPIA_PREPEND_BOS — training doesn't use BOS, matching the GainLoRA baseline.)
export SEPIA_USE_GQA=1
export SEPIA_TOKENIZER_USE_FAST=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

exec "${SCRIPT_DIR}/run_sepia_trace_llama_eval.sh" "$@"
