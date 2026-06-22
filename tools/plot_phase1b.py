#!/usr/bin/env python3
"""Phase 1b figures: the int8 (Q8_0) re-baseline.

Parallels the Phase 1 figures (tools/plot_phase1.py), now on the committed int8
high-precision tier (see docs/moe-apex-results.md "Phase 1b"):

  1. pipeline  (docs/images/phase1b_pipeline.png) — per-layer decode pipeline
     (load on demand) on int8 cold reads. Load now dwarfs compute by ~13x
     (vs ~9x at Q4) — int8 is even more load-bound. Mirrors the "load on demand"
     row of the paper's Figure 1; Phase 2 can add a "with cache" row.
  2. breakdown (docs/images/phase1b_q4_vs_int8.png) — one stacked bar each for
     Q4_K_M and int8, both cold (offloaded) reads. int8 moves 1.9x the bytes per
     token and is therefore more read-bound (86% -> 90%). This is the byte term
     that Phase 3 (adaptive precision) attacks.

(The 8-thread decode optimum is a one-off methodology finding; it lives as a
table in the doc, not a figure.)

Values are the ones recorded in docs/moe-apex-results.md (Qwen3-30B-A3B, 8 cores,
NVMe, cold reads), so the figures and the doc stay in sync.

Usage:
    python3 tools/plot_phase1b.py [--outdir docs/images]
"""
import argparse
import os
import sys

C_READ, C_COMPUTE, C_OTHER = "#2f6db0", "#e08a1e", "#9aa0a6"
N_LAYERS = 48  # Qwen3-30B-A3B

# Cold (offloaded) decode composition, ms per decode token, and bytes read per token.
Q4_COLD   = {"read": 707.0,  "compute": 76.0,  "nonexpert": 39.6, "mb": 870.9}   # Phase 1
INT8_COLD = {"read": 1480.0, "compute": 115.0, "nonexpert": 50.0, "mb": 1668.9}  # Phase 1b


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
    ax.set_title("Per-layer decode pipeline (load on demand) — int8, per-layer averages, "
                 "cold reads.  Load ≈ %.0f× compute." % (ld / cp), fontsize=10)
    ax.legend(handles=[Patch(color=C_OTHER, label=f"non-expert  {ne:.1f} ms"),
                       Patch(color=C_READ, label=f"expert load  {ld:.1f} ms"),
                       Patch(color=C_COMPUTE, label=f"expert compute  {cp:.1f} ms")],
              loc="upper right", fontsize=8, ncol=3, frameon=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_precision(out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    rows = [("int8 (Q8_0)", INT8_COLD), ("Q4_K_M", Q4_COLD)]  # int8 on top
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for y, (name, v) in enumerate(rows):
        total = v["read"] + v["compute"] + v["nonexpert"]
        left = 0.0
        for key, color in (("read", C_READ), ("compute", C_COMPUTE), ("nonexpert", C_OTHER)):
            ax.barh(y, v[key], left=left, height=0.55, color=color, edgecolor="white")
            if v[key] / total > 0.06:
                ax.text(left + v[key] / 2, y, f"{v[key]:.0f} ms",
                        ha="center", va="center", color="white", fontsize=9)
            left += v[key]
        ax.text(total + 25, y, f"total {total:.0f} ms/tok   "
                f"({v['mb']:.0f} MB read, {100*v['read']/total:.0f}% read)",
                ha="left", va="center", fontsize=9)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, INT8_COLD["read"] + INT8_COLD["compute"] + INT8_COLD["nonexpert"] + 620)
    ax.set_xlabel("milliseconds per decode token")
    ax.set_title("Decode time per token, experts offloaded (cold reads) — "
                 "int8 moves 1.9x the bytes, more read-bound", fontsize=10)
    ax.legend(handles=[Patch(color=C_READ, label="expert read"),
                       Patch(color=C_COMPUTE, label="expert compute"),
                       Patch(color=C_OTHER, label="non-expert")],
              loc="upper right", fontsize=8, ncol=3, frameon=False)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/images")
    args = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        sys.exit("matplotlib not installed: sudo apt install -y python3-matplotlib")
    os.makedirs(args.outdir, exist_ok=True)

    pipe = os.path.join(args.outdir, "phase1b_pipeline.png")
    brk = os.path.join(args.outdir, "phase1b_q4_vs_int8.png")
    plot_pipeline(INT8_COLD, N_LAYERS, pipe)
    plot_precision(brk)
    print(f"wrote {pipe} and {brk}")


if __name__ == "__main__":
    main()
