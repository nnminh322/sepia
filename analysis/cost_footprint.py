#!/usr/bin/env python3
"""Footprint + overhead measurement for GeoLoRA (experiment E14).

  * signature footprint: total bytes of the stored router/signatures, and the
    per-task O(K*d) breakdown, contrasted with the O(n*d) cost of replaying raw
    embeddings.
  * DR overhead: parses a training log for the ``[DR]`` lines to report how many
    task pairs opened and (if logged) the fraction of samples that went through
    the teacher forward. DR adds ~2x forward only on gated train samples and 0 at
    inference.

Usage:
  python measure_cost.py --router_dir <run>/sepia_router [--log <run>/train.log] \
      [--d 1024] [--avg_n 800]
"""
from __future__ import annotations

import argparse
import os
import re


def dir_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def parse_dr_log(log_path: str):
    if not log_path or not os.path.exists(log_path):
        return []
    lines = []
    pat = re.compile(r"\[DR\][^\n]*")
    with open(log_path, "r", errors="ignore") as f:
        for ln in f:
            if "[DR]" in ln:
                m = pat.search(ln)
                if m:
                    lines.append(m.group(0).strip())
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--router_dir", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--d", type=int, default=1024, help="embedding dim (for O(Kd) vs O(nd))")
    ap.add_argument("--avg_n", type=int, default=800, help="avg samples/task (for replay contrast)")
    ap.add_argument("--K", type=int, default=5)
    args = ap.parse_args()

    b = dir_bytes(args.router_dir)
    print(f"[footprint] signature/router dir: {args.router_dir}")
    print(f"[footprint] total stored bytes    : {b:,} ({b/1e6:.2f} MB)")
    # analytic contrast (float32): signature O(K*d) vs raw-embedding replay O(n*d)
    sig_floats = 2 * args.K * args.d          # mu + diag-var per component
    replay_floats = args.avg_n * args.d
    print(f"[footprint] per-task signature    : ~{sig_floats:,} floats (2*K*d, K={args.K}, d={args.d})")
    print(f"[footprint] per-task raw replay   : ~{replay_floats:,} floats (n*d, n={args.avg_n})")
    print(f"[footprint] compression vs replay : ~{replay_floats/max(sig_floats,1):.1f}x smaller")

    dr = parse_dr_log(args.log)
    if dr:
        print(f"\n[DR overhead] {len(dr)} [DR] log line(s):")
        for ln in dr[:20]:
            print("  ", ln)
        print("[DR overhead] note: ~2x forward only on gated train samples; 0 at inference.")
    else:
        print("\n[DR overhead] no [DR] lines found (DR off, or --log not given).")


if __name__ == "__main__":
    main()
