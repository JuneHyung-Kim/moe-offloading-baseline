#!/usr/bin/env python3
"""Phase 1 figures: where does decode time go, and why?

Renders two figures for the SSD-offloaded edge regime (cold reads), both making
the same point — **expert loading dominates**, the bottleneck that motivates
caching, mixed precision, and prefetching:

  1. pipeline  (docs/phase1_pipeline.png)  — a per-layer timeline of the
     load-on-demand pipeline: each layer runs [non-expert] -> [expert load] ->
     [expert compute] serially, and the load block dwarfs compute. Uses measured
     per-layer averages (total / (n_layers * decode_steps)); with no cache every
     layer loads its experts, so layers are ~uniform and the average is
     representative. Mirrors the "load on demand" row of the paper's Figure 1;
     later phases can add "with cache" / "with prefetch" rows.
  2. breakdown (docs/phase1_decode_breakdown.png) — one stacked bar of total
     per-token decode time split into read / compute / non-expert.

Usage:
    python3 tools/plot_phase1.py [--json metrics.json] [--layers 48] [--outdir docs]

With --json the split is taken from a run's --metrics-json (decode_*_ms /
decode_steps). Without it, the values recorded in docs/moe-apex-results.md
(Qwen3-30B-A3B Q4_K_M, cold reads) are used.
"""
import argparse
import json
import os
import sys

# Recorded Phase 1 cold-read run (docs/moe-apex-results.md), per decode token, ms.
DEFAULT = {"read": 707.0, "compute": 76.0, "nonexpert": 39.6}
N_LAYERS = 48  # Qwen3-30B-A3B

C_READ, C_COMPUTE, C_OTHER = "#2f6db0", "#e08a1e", "#9aa0a6"


def per_token(path):
    if not path:
        return dict(DEFAULT)
    with open(path) as f:
        m = json.load(f)
    steps = max(1, m.get("decode_steps", 1))
    return {"read": m["decode_expert_load_ms"] / steps,
            "compute": m["decode_expert_compute_ms"] / steps,
            "nonexpert": m["decode_nonexpert_ms"] / steps}


def plot_breakdown(v, out):
    import matplotlib.pyplot as plt
    total = v["read"] + v["compute"] + v["nonexpert"]
    segs = [("expert read", v["read"], C_READ),
            ("expert compute", v["compute"], C_COMPUTE),
            ("non-expert", v["nonexpert"], C_OTHER)]
    fig, ax = plt.subplots(figsize=(9, 2.2))
    left = 0.0
    for label, val, color in segs:
        ax.barh(0, val, left=left, color=color, edgecolor="white", label=label)
        if val / total > 0.06:
            ax.text(left + val / 2, 0, f"{label}\n{val:.0f} ms ({100*val/total:.0f}%)",
                    ha="center", va="center", color="white", fontsize=9)
        left += val
    ax.set_xlim(0, total * 1.02); ax.set_ylim(-0.5, 0.5); ax.set_yticks([])
    ax.set_xlabel("milliseconds per decode token")
    ax.set_title("Decode time per token — Qwen3-30B-A3B Q4_K_M, experts offloaded "
                 "(cold reads)", fontsize=10)
    ax.text(total, 0.42, f"total {total:.0f} ms/tok", ha="right", va="bottom", fontsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    return total


def plot_pipeline(v, n_layers, out, n_show=4):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    ne, ld, cp = (v["nonexpert"] / n_layers, v["read"] / n_layers, v["compute"] / n_layers)
    layer_ms = ne + ld + cp
    fig, ax = plt.subplots(figsize=(10, 2.4))
    x = 0.0
    for i in range(n_show):
        for val, color in ((ne, C_OTHER), (ld, C_READ), (cp, C_COMPUTE)):
            ax.barh(0, val, left=x, height=0.6, color=color, edgecolor="white")
            x += val
        ax.text(i * layer_ms + layer_ms / 2, 0.45, f"layer {i+1}",
                ha="center", va="bottom", fontsize=9)
        ax.axvline(x, color="white", lw=1)
    ax.text(x + layer_ms * 0.15, 0, f"⋯  ×{n_layers} layers",
            ha="left", va="center", fontsize=10, color="#444")
    ax.set_xlim(0, x + layer_ms * 1.4); ax.set_ylim(-0.6, 0.8); ax.set_yticks([])
    ax.set_xlabel("milliseconds (one decode token, layers run serially)")
    ax.set_title("Per-layer decode pipeline (load on demand) — per-layer averages, "
                 "cold reads.  Load ≈ %.0f× compute." % (ld / cp), fontsize=10)
    ax.legend(handles=[Patch(color=C_OTHER, label=f"non-expert  {ne:.1f} ms"),
                       Patch(color=C_READ, label=f"expert load  {ld:.1f} ms"),
                       Patch(color=C_COMPUTE, label=f"expert compute  {cp:.1f} ms")],
              loc="upper right", fontsize=8, ncol=3, frameon=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="a run's --metrics-json file")
    ap.add_argument("--layers", type=int, default=N_LAYERS)
    ap.add_argument("--outdir", default="docs/images")
    args = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        sys.exit("matplotlib not installed: sudo apt install -y python3-matplotlib")

    os.makedirs(args.outdir, exist_ok=True)
    v = per_token(args.json)
    pipe = os.path.join(args.outdir, "phase1_pipeline.png")
    brk = os.path.join(args.outdir, "phase1_decode_breakdown.png")
    plot_pipeline(v, args.layers, pipe)
    total = plot_breakdown(v, brk)
    print(f"wrote {pipe} and {brk}")
    print(f"per token: read {v['read']:.0f} / compute {v['compute']:.0f} / "
          f"non-expert {v['nonexpert']:.0f} ms (total {total:.0f}); "
          f"per layer: load {v['read']/args.layers:.1f} / compute {v['compute']/args.layers:.1f} ms")


if __name__ == "__main__":
    main()
