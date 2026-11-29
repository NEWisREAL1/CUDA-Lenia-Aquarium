#!/usr/bin/env python3
"""Clean benchmark plots for gpu_tiled vs gpu_naive.

usage:  python scripts/plot_tiled.py <result_dir>

Writes to <result_dir>:
  tiled_speedup.png       speedup × vs gpu_naive, one line per coarsen mode
  tiled_runtime.png       ms/step absolute, tiled variants + naive baseline
  tiled_summary.csv       clean table: size, coarsen, fuse_src, ms, speedup
"""
import argparse
import csv
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── short label helpers ────────────────────────────────────────────────────────

def parse_knobs(s):
    """'block=32x8;coarsen=2x2;fuse_src=true;const_w=true' → dict"""
    d = {}
    for part in (s or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k.strip()] = v.strip()
    return d

def short_label(impl, knobs_str):
    """Readable 1-line label for legend."""
    if impl == "gpu_naive":
        return "naive (baseline)"
    kv = parse_knobs(knobs_str)
    coarsen = kv.get("coarsen", "?")
    fuse    = kv.get("fuse_src", "?")
    fuse_s  = "fuse" if fuse == "true" else "no-fuse"
    return f"tiled {coarsen} {fuse_s}"

# ── read & summarize ───────────────────────────────────────────────────────────

def read_rows(d):
    p = os.path.join(d, "bench.csv")
    if not os.path.exists(p):
        sys.exit(f"no bench.csv in {d}")
    with open(p, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "OK"]
    if not rows:
        sys.exit("no status=OK rows in bench.csv")
    return rows

def summarize(rows):
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        key = (r["impl"], r.get("knobs", ""), int(r["nx"]))
        groups[key].append(float(r["per_step_ms"]))
    out = []
    for (impl, knobs, nx), vals in sorted(groups.items()):
        out.append({
            "impl":   impl,
            "knobs":  knobs,
            "size":   nx,
            "label":  short_label(impl, knobs),
            "median_ms": statistics.median(vals),
            "std_ms":    statistics.stdev(vals) if len(vals) > 1 else 0.0,
        })
    return out

# ── color palette ──────────────────────────────────────────────────────────────

# Fixed: naive = grey, tiled variants get distinct colors
NAIVE_COLOR = "#aaaaaa"
TILED_COLORS = [
    "#257de0",  # 1x1 no-fuse
    "#7db8f7",  # 1x1 fuse
    "#f47230",  # 2x2 no-fuse
    "#f9b080",  # 2x2 fuse
    "#00b894",  # 4x1 no-fuse
    "#7dd9c0",  # 4x1 fuse
    "#6a4ce2",  # 4x2 no-fuse
    "#b8a4f8",  # 4x2 fuse
]

def assign_colors(summary):
    """Return {label: color} — naive always grey, tiled get TILED_COLORS in order."""
    tiled_labels = []
    seen = set()
    for r in summary:
        lb = r["label"]
        if lb not in seen and r["impl"] != "gpu_naive":
            tiled_labels.append(lb)
            seen.add(lb)
    colors = {}
    for i, lb in enumerate(tiled_labels):
        colors[lb] = TILED_COLORS[i % len(TILED_COLORS)]
    colors["naive (baseline)"] = NAIVE_COLOR
    return colors

# ── style helpers ──────────────────────────────────────────────────────────────

INK, INK2, GRID = "#191919", "#555555", "#e8e8e8"

def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)

def size_axis(ax, sizes):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s}²" for s in sizes], fontsize=9)
    ax.minorticks_off()

# ── plots ──────────────────────────────────────────────────────────────────────

def plot_speedup(summary, colors, out):
    """Speedup vs gpu_naive, one line per tiled variant."""
    # Build naive baseline: size → ms
    naive_ms = {}
    for r in summary:
        if r["impl"] == "gpu_naive":
            naive_ms[r["size"]] = r["median_ms"]
    if not naive_ms:
        print("[warn] no gpu_naive rows — skipping speedup plot")
        return

    # Group tiled rows by label
    from collections import defaultdict
    by_label = defaultdict(list)
    for r in summary:
        if r["impl"] != "gpu_naive":
            by_label[r["label"]].append(r)

    sizes = sorted(naive_ms)

    # Sort labels so fastest (highest speedup at largest size) is on top
    def best_speedup(label):
        pts = [(r["size"], naive_ms.get(r["size"], 1) / r["median_ms"])
               for r in by_label[label] if r["size"] in naive_ms]
        return max((v for _, v in pts), default=0)
    ordered = sorted(by_label, key=best_speedup, reverse=True)

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=140)

    for lb in ordered:
        pts = sorted(
            (r["size"], naive_ms[r["size"]] / r["median_ms"])
            for r in by_label[lb]
            if r["size"] in naive_ms
        )
        if not pts:
            continue
        xs, ys = zip(*pts)
        c = colors.get(lb, "#888888")
        lw = 2.5 if "fuse" in lb and "no-fuse" not in lb else 1.5
        ls = "-" if "fuse" in lb and "no-fuse" not in lb else "--"
        ax.plot(xs, ys, color=c, linewidth=lw, linestyle=ls,
                marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=1.5, label=lb, zorder=3)

    # Baseline reference at y=1
    ax.axhline(1.0, color=NAIVE_COLOR, linewidth=1.5, linestyle=":", label="naive (baseline)")

    size_axis(ax, sizes)
    style(ax, "gpu_tiled speedup vs gpu_naive", "grid size", "speedup  (×)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2,
              loc="upper left", bbox_to_anchor=(0.01, 0.99))
    fig.tight_layout()
    path = os.path.join(out, "tiled_speedup.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  → {path}")


def plot_runtime(summary, colors, out):
    """Absolute ms/step — naive + all tiled variants."""
    from collections import defaultdict
    by_label = defaultdict(list)
    for r in summary:
        by_label[r["label"]].append(r)

    sizes = sorted({r["size"] for r in summary})

    # Draw naive first (thick grey), then tiled on top
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=140)

    for lb in sorted(by_label):
        pts = sorted((r["size"], r["median_ms"]) for r in by_label[lb])
        xs, ys = zip(*pts)
        c = colors.get(lb, "#888888")
        is_naive = (lb == "naive (baseline)")
        lw = 2.0 if is_naive else 1.8
        ls = ":" if is_naive else "-"
        zorder = 2 if is_naive else 3
        ax.plot(xs, ys, color=c, linewidth=lw, linestyle=ls,
                marker="o", markersize=6, markeredgecolor="white",
                markeredgewidth=1.5, label=lb, zorder=zorder)

    ax.set_yscale("log")
    size_axis(ax, sizes)
    style(ax, "Median time per step  (lower = better)", "grid size", "ms / step  (log scale)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2,
              loc="upper left", bbox_to_anchor=(0.01, 0.99))
    fig.tight_layout()
    path = os.path.join(out, "tiled_runtime.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  → {path}")


def write_summary_csv(summary, out):
    """Clean CSV with short labels + speedup column."""
    naive_ms = {r["size"]: r["median_ms"]
                for r in summary if r["impl"] == "gpu_naive"}

    path = os.path.join(out, "tiled_summary.csv")
    fields = ["label", "coarsen", "fuse_src", "size", "median_ms", "std_ms", "speedup_vs_naive"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(summary, key=lambda x: (x["label"], x["size"])):
            kv = parse_knobs(r["knobs"])
            nb = naive_ms.get(r["size"])
            speedup = f"{nb / r['median_ms']:.3f}" if nb else ""
            w.writerow({
                "label":    r["label"],
                "coarsen":  kv.get("coarsen", ""),
                "fuse_src": kv.get("fuse_src", ""),
                "size":     r["size"],
                "median_ms": f"{r['median_ms']:.4f}",
                "std_ms":    f"{r['std_ms']:.4f}",
                "speedup_vs_naive": speedup,
            })
    print(f"  → {path}")
    return path


def print_summary_table(summary):
    """Print clean speedup table to terminal."""
    naive_ms = {r["size"]: r["median_ms"]
                for r in summary if r["impl"] == "gpu_naive"}

    sizes = sorted(naive_ms)
    tiled = [r for r in summary if r["impl"] != "gpu_naive"]

    # Collect unique labels in a stable order
    seen = {}
    for r in sorted(tiled, key=lambda x: x["label"]):
        seen.setdefault(r["label"], []).append(r)

    # Header
    col_w = 22
    header = f"{'config':<{col_w}}" + "".join(f"{s}²".center(10) for s in sizes)
    print("\n── Speedup vs gpu_naive (×) ──────────────────────────")
    print(header)
    print("─" * len(header))

    for lb, rows in seen.items():
        row_ms = {r["size"]: r["median_ms"] for r in rows}
        cells = []
        for s in sizes:
            if s in row_ms and s in naive_ms:
                cells.append(f"{naive_ms[s] / row_ms[s]:.2f}×".center(10))
            else:
                cells.append("  —   ".center(10))
        print(f"{lb:<{col_w}}" + "".join(cells))

    print()

# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="result directory containing bench.csv")
    ap.add_argument("--out", help="output directory (default: same as input)")
    a = ap.parse_args()
    out = a.out or a.dir

    rows    = read_rows(a.dir)
    summary = summarize(rows)
    colors  = assign_colors(summary)

    print(f"Loaded {len(rows)} rows  →  {len(summary)} (impl, knobs, size) groups")

    print_summary_table(summary)

    plot_speedup(summary, colors, out)
    plot_runtime(summary, colors, out)
    csv_path = write_summary_csv(summary, out)

    print(f"\nDone. Summary CSV:")
    # Also pretty-print the CSV
    with open(csv_path, newline="") as f:
        for line in f:
            print(" ", line, end="")

if __name__ == "__main__":
    main()
