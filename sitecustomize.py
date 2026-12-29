"""Auto-imported by Python at interpreter startup (when this dir is on PYTHONPATH).

When ``SEPIA_USE_GQA=1``, patch the forked ``LlamaAttention`` to the GQA-capable variant
BEFORE any model is built. Unlike a ``$PYTHON_BIN`` shim, this also fires inside
deepspeed-spawned worker processes (they inherit the env + PYTHONPATH), which is how the
LLaMA pipeline actually launches training. Gated by the env var: with no ``SEPIA_USE_GQA``
it is a no-op, so LLaMA-2 (7B/13B) runs are completely unaffected.

Activated only by ``run_sepia_trace_llama3_cl.sh`` (which exports SEPIA_USE_GQA=1 + PYTHONPATH).
"""

import os

if os.environ.get("SEPIA_USE_GQA") == "1":
    try:
        import sys

        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in sys.path:
            sys.path.insert(0, _here)  # so `import src.…` resolves at startup

        import src.sigroute.backbone.llama as _lg
        import src.sigroute.backbone.llama3 as _lg3

        _lg.LlamaAttention = _lg3.LlamaAttentionGQA
        print("[GQA] sitecustomize: LlamaAttention -> LlamaAttentionGQA "
              "(LLaMA-3 GQA + rope_theta active; LLaMA-2 unchanged)", flush=True)
    except Exception as _exc:  # never break interpreter startup
        print(f"[GQA] sitecustomize patch FAILED: {type(_exc).__name__}: {_exc}", flush=True)
