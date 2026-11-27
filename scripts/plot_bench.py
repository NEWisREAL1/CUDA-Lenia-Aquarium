#!/usr/bin/env python3
"""Plot bench.csv produced by `lenia run` (analysis only -- all numbers come from the C++ harness).

usage: python scripts/plot_bench.py <result_dir> [<result_dir> ...] [--out <dir>]

Writes into --out (default: the first result dir):
  runtime_vs_size.png   median ms/step vs grid side (log-log), one line per impl/knobs
  speedup_vs_cpu_ref.png / speedup_vs_gpu_naive.png   (when that baseline and >1 series are present)
  stage_breakdown.png   median per-step time split into h2d / conv / growth / d2h / other
  bench_summary.csv     the medians/std the plots are drawn from (table view)
Only rows with status=OK are used. Requires matplotlib.
"""
import argparse
import csv
import os
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots, fixed order (validated reference palette, light surface).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STAGES = ["h2d_ms", "conv_ms", "growth_ms", "d2h_ms", "other_ms"]
FIXED_ORDER = ["cpu_ref", "gpu_naive"]  # color follows the implementation, never its rank


def read_rows(dirs):
    rows = []
    for d in dirs:
        p = os.path.join(d, "bench.csv")
        if not os.path.exists(p):
            sys.exit(f"no bench.csv in {d}")
        with open(p, newline="") as f:
            rows += [r for r in csv.DictReader(f) if r["status"] == "OK"]
    if not rows:
        sys.exit("no status=OK rows")
    return rows


def series_key(r):
    return r["impl"] + (f" [{r['knobs']}]" if r["knobs"] else "")


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(series_key(r), r["impl"], int(r["nx"]))].append(r)
    out = []
    for (key, impl, n), rs in sorted(groups.items()):
        steps = [float(r["steps"]) for r in rs]
        per = [float(r["per_step_ms"]) for r in rs]
        rec = {"series": key, "impl": impl, "size": n, "repeats": len(rs), "steps": int(steps[0]),
               "median_ms": statistics.median(per), "std_ms": statistics.stdev(per) if len(per) > 1 else 0.0}
        for s in STAGES:
            rec[s] = statistics.median(float(r[s] or 0) / float(r["steps"]) for r in rs)
        out.append(rec)
    return out


def colors_for(series_impl):
    impls = sorted(set(series_impl.values()), key=lambda i: (FIXED_ORDER.index(i) if i in FIXED_ORDER else 99, i))
    keys = sorted(series_impl, key=lambda k: (impls.index(series_impl[k]), k))
    if len(keys) > len(SERIES):
        sys.exit(f"{len(keys)} series > {len(SERIES)} colors: split the plot (fewer impls/knobs per run)")
    return {k: SERIES[i] for i, k in enumerate(keys)}, keys


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def size_axis(ax, sizes):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{s}²" for s in sizes])
    ax.minorticks_off()


def plot_lines(summary, colors, keys, out, value, title, ylabel, fname, logy=True):
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
    sizes = sorted({r["size"] for r in summary})
    for k in keys:
        pts = sorted((r["size"], value(r)) for r in summary if r["series"] == k and value(r) is not None)
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=colors[k], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label=k)
        ax.annotate(k, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
    size_axis(ax, sizes)
    if logy:
        ax.set_yscale("log")
    style(ax, title, "grid size", ylabel)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def plot_stages(summary, keys, out):
    recs = [r for k in keys for r in sorted(summary, key=lambda r: r["size"]) if r["series"] == k]
    multi = {i for i in {r["impl"] for r in recs} if len({r["series"] for r in recs if r["impl"] == i}) > 1}
    # Short tick labels: impl + size; knobs only when one impl was run with several knob sets.
    labels = [(r["series"].replace(" [", "\n[") if r["impl"] in multi else r["impl"]) + f"\n{r['size']}²"
              for r in recs]
    # Share of the measured stage time (100% stacked, linear): shows e.g. the transfer-bound share.
    fig, ax = plt.subplots(figsize=(max(7.5, 0.55 * len(recs) + 2), 4.8), dpi=130)
    totals = [sum(r[s] for s in STAGES) or 1.0 for r in recs]
    bottom = [0.0] * len(recs)
    for i, s in enumerate(STAGES):  # stage -> fixed color slot (h2d is always blue, conv orange, ...)
        vals = [100.0 * r[s] / t for r, t in zip(recs, totals)]
        if not any(vals):
            continue
        ax.bar(range(len(recs)), vals, bottom=bottom, color=SERIES[i], edgecolor="white", linewidth=2,
               width=0.7, label=s.replace("_ms", ""))
        bottom = [b + v for b, v in zip(bottom, vals)]
    for x, r, t in zip(range(len(recs)), recs, totals):
        ax.annotate(f"{t:,.0f} ms" if t >= 100 else f"{t:.3g} ms", (x, 100), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=7, color=INK2)
    ax.set_ylim(0, 112)
    ax.set_xticks(range(len(recs)))
    ax.set_xticklabels(labels, fontsize=7, rotation=0)
    style(ax, "Share of per-step stage time (median; label = stage total per step)", "", "% of stage time")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.13))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "stage_breakdown.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or a.dirs[0]
    os.makedirs(out, exist_ok=True)

    summary = summarize(read_rows(a.dirs))
    colors, keys = colors_for({r["series"]: r["impl"] for r in summary})
    # Baseline series per implementation: its only series, or the first one (sorted) if it was run
    # with several knob combinations (e.g. "gpu_naive [block=16x16]").
    base_series = {}
    for k in sorted({r["series"] for r in summary}):
        impl = next(r["impl"] for r in summary if r["series"] == k)
        base_series.setdefault(impl, k)
    for ref in ("cpu_ref", "gpu_naive"):
        if ref in base_series:
            print(f"speedup baseline for {ref}: {base_series[ref]}")
    base = {(r["impl"], r["size"]): r["median_ms"] for r in summary if base_series.get(r["impl"]) == r["series"]}

    with open(os.path.join(out, "bench_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) + ["speedup_vs_cpu_ref", "speedup_vs_gpu_naive"])
        w.writeheader()
        for r in summary:
            row = dict(r)
            for ref in ("cpu_ref", "gpu_naive"):
                b = base.get((ref, r["size"]))
                row[f"speedup_vs_{ref}"] = f"{b / r['median_ms']:.4g}" if b else ""
            w.writerow(row)

    plot_lines(summary, colors, keys, out, lambda r: r["median_ms"], "Median time per step vs grid size",
               "ms / step (log)", "runtime_vs_size.png")
    for ref in ("cpu_ref", "gpu_naive"):
        if any(r["impl"] == ref for r in summary) and len(keys) > 1:
            plot_lines(summary, colors, keys, out,
                       lambda r, ref=ref: (base[(ref, r["size"])] / r["median_ms"]) if (ref, r["size"]) in base else None,
                       f"Speedup vs {ref} (median ms/step ratio)", "speedup (×, log)", f"speedup_vs_{ref}.png")
    plot_stages(summary, keys, out)
    print(f"wrote plots and bench_summary.csv to {out}")


if __name__ == "__main__":
    main()
