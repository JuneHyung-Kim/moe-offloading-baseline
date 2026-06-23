#!/usr/bin/env python3
"""Phase 2 figures: the resident expert cache (LCU).

Two axes, one cold-reads capacity sweep (see docs/moe-apex-results.md "Phase 2"):

  1. hit-rate  (docs/images/phase2_hitrate.png) — AXIS A, the mechanism. Cache
     hit-rate and flash bytes/tok vs. cache capacity. Hardware-independent and
     deterministic: "with X DRAM you capture Y% of the per-token re-reads." This
     is the portable result; it transfers to a slower edge device unchanged.
  2. latency   (docs/images/phase2_latency.png) — AXIS B, this box. Decode ms/tok
     vs. capacity under cold reads (the offloaded regime), i.e. Axis A's hit-rate
     projected onto this NVMe's bandwidth. C=0 is the Phase 1b no-cache anchor, so
     the Phase 1 -> Phase 2 speedup is the gap from the leftmost point.

cold-reads neutralizes the OS page cache so the LCU cache of size C is the only
cache (otherwise the page cache would confound). hit-rate is read from any run
(deterministic); ms/tok is the median over the runs.

Usage:
    python3 tools/plot_phase2.py [--json-dir DIR] [--outdir docs/images]
"""
import argparse
import glob
import json
import os
import re
import sys
from statistics import median

C_HIT, C_BYTES, C_MS, C_BASE = "#2f6db0", "#e08a1e", "#2f6db0", "#9aa0a6"


def aggregate(json_dir):
    """Group cN_rR.json runs by capacity C -> {hit, ms, mb_per_tok, gb}."""
    runs = {}  # C -> list of metric dicts
    for path in glob.glob(os.path.join(json_dir, "c*_r*.json")):
        m = re.search(r"c(\d+)_r(\d+)\.json$", os.path.basename(path))
        if not m:
            continue
        try:
            with open(path) as f:
                runs.setdefault(int(m.group(1)), []).append(json.load(f))
        except (json.JSONDecodeError, OSError):
            continue

    # One expert slot (gate+up+down) in bytes, from any cached run: cache_bytes / C.
    slot_bytes = None
    for C, rs in runs.items():
        if C > 0 and rs and rs[0].get("cache_bytes"):
            slot_bytes = rs[0]["cache_bytes"] / C
            break
    if slot_bytes is None:
        sys.exit("no cached run found to derive the expert slot size")

    out = {}
    for C, rs in sorted(runs.items()):
        ms = median(r["decode_ms_per_tok"] for r in rs)
        steps = rs[0]["decode_steps"]
        hits = rs[0]["decode_cache_hits"]
        misses = rs[0]["decode_cache_misses"]
        if C == 0:
            # No cache: every selected expert is re-read every token. The per-token
            # query count equals a cached run's hits+misses (same selection).
            any_cached = next(r for c2, l in runs.items() if c2 > 0 for r in l)
            q = any_cached["decode_cache_hits"] + any_cached["decode_cache_misses"]
            per_tok = q / any_cached["decode_steps"]
            hit = 0.0
            mb = per_tok * slot_bytes / 1e6
        else:
            q = hits + misses
            hit = 100.0 * hits / q if q else 0.0
            mb = (misses / steps) * slot_bytes / 1e6
        out[C] = {"hit": hit, "ms": ms, "mb": mb, "gb": C * slot_bytes / 1e9,
                  "runs": len(rs)}
    return out, slot_bytes


def plot_hitrate(data, out):
    import matplotlib.pyplot as plt
    caps = [c for c in data if c > 0]
    hit = [data[c]["hit"] for c in caps]
    mb = [data[c]["mb"] for c in caps]
    base_mb = data[0]["mb"] if 0 in data else None

    fig, axL = plt.subplots(figsize=(7.5, 4.0))
    axL.plot(caps, hit, "-o", color=C_HIT, label="decode hit-rate")
    axL.set_xscale("log", base=2)
    axL.set_xticks(caps); axL.set_xticklabels([str(c) for c in caps])
    axL.set_xlabel("expert-cache capacity (slots; one slot = one expert)")
    axL.set_ylabel("decode hit-rate (%)", color=C_HIT)
    axL.set_ylim(0, 100)
    axL.tick_params(axis="y", labelcolor=C_HIT)
    for c, h in zip(caps, hit):
        axL.annotate(f"{h:.0f}%", (c, h), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=8, color=C_HIT)

    axR = axL.twinx()
    axR.plot(caps, mb, "--s", color=C_BYTES, label="flash bytes/tok")
    axR.set_ylabel("decode flash read (MB/tok)", color=C_BYTES)
    axR.tick_params(axis="y", labelcolor=C_BYTES)
    axR.set_ylim(0, (base_mb or max(mb)) * 1.05)
    if base_mb:
        axR.axhline(base_mb, ls=":", color=C_BASE, lw=1)
        axR.annotate(f"no-cache baseline {base_mb:.0f} MB/tok (Phase 1b)",
                     (caps[0], base_mb), textcoords="offset points", xytext=(4, -12),
                     fontsize=8, color="#555")

    axL.set_title("Axis A — reuse capture (LCU, cold reads): hit-rate & flash bytes "
                  "vs. capacity\nhardware-independent; the portable Phase 2 result",
                  fontsize=10)
    axL.grid(True, which="both", axis="x", ls=":", alpha=0.4)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def plot_latency(data, out):
    import matplotlib.pyplot as plt
    caps = [c for c in data if c > 0]
    ms = [data[c]["ms"] for c in caps]
    base = data[0]["ms"] if 0 in data else None

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(caps, ms, "-o", color=C_MS, label="decode ms/tok (with cache)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(caps); ax.set_xticklabels([str(c) for c in caps])
    ax.set_xlabel("expert-cache capacity (slots)")
    ax.set_ylabel("decode ms/tok (cold reads)")
    ax.set_ylim(0, (base or max(ms)) * 1.1)
    for c, m in zip(caps, ms):
        sp = f"{base / m:.1f}x" if base else ""
        ax.annotate(f"{m:.0f}\n{sp}", (c, m), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=C_MS)
    if base:
        ax.axhline(base, ls="--", color=C_BASE, lw=1.2)
        ax.annotate(f"no-cache baseline {base:.0f} ms/tok (C=0, Phase 1b)",
                    (caps[0], base), textcoords="offset points", xytext=(4, 6),
                    fontsize=8, color="#555")
    ax.set_title("Axis B — decode latency on this box (cold reads, offloaded): "
                 "ms/tok vs. capacity\nAxis A's hit-rate projected onto this NVMe; "
                 "C=0 is the Phase 1 -> 2 anchor", fontsize=10)
    ax.grid(True, which="both", axis="x", ls=":", alpha=0.4)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-dir", required=True, help="dir of cN_rR.json sweep runs")
    ap.add_argument("--outdir", default="docs/images")
    args = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        sys.exit("matplotlib not installed: sudo apt install -y python3-matplotlib")

    data, slot_bytes = aggregate(args.json_dir)
    print(f"slot = {slot_bytes/1e6:.2f} MB (gate+up+down, one expert)")
    print(f"{'C':>6} {'GB':>6} {'hit%':>6} {'MB/tok':>8} {'ms/tok':>8} {'runs':>5}")
    for C, d in sorted(data.items()):
        print(f"{C:>6} {d['gb']:>6.1f} {d['hit']:>6.1f} {d['mb']:>8.0f} "
              f"{d['ms']:>8.1f} {d['runs']:>5}")

    os.makedirs(args.outdir, exist_ok=True)
    hr = os.path.join(args.outdir, "phase2_hitrate.png")
    lat = os.path.join(args.outdir, "phase2_latency.png")
    plot_hitrate(data, hr)
    plot_latency(data, lat)
    print(f"wrote {hr} and {lat}")


if __name__ == "__main__":
    main()
