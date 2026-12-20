"""
benchmark.py - Task 4: T1 vs Tp, Speedup S = T1 / Tp, Efficiency E = S / p.

GUI calls BenchmarkSuite. It can also be run without the GUI:
    python benchmark.py --kind images --items 500 --cores 1 2 4 8
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per process, otherwise T1 is not single-core

import argparse
import csv
import platform
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import psutil

from shared_engine import GB, ParallelEngine, RESOLUTIONS


@dataclass
class Row:
    cores: int
    seconds: float
    speedup: float
    efficiency: float
    checksum: int


def make_row(cores, seconds, t1, checksum):
    s = t1 / seconds
    return Row(cores, seconds, s, s / cores, checksum)


class BenchmarkSuite:
    def __init__(self, engine):
        self.engine = engine
        self.rows = []

    def run(self, core_counts, repeats=1, on_status=None, on_progress=None, on_row=None):
        counts = sorted(set(core_counts) | {1})       # T1 is always measured
        self.rows = []
        t1 = None
        for p in counts:
            times, last = [], None
            for r in range(repeats):
                if on_status:
                    on_status(f"Benchmarking p = {p}   (run {r + 1}/{repeats})")
                last = self.engine.run(p, on_progress)
                times.append(last.seconds)
            tp = statistics.median(times)
            if p == 1:
                t1 = tp
            row = make_row(p, tp, t1, last.checksum)
            self.rows.append(row)
            if on_row:
                on_row(row, list(self.rows))
        return self.rows


def draw(fig, rows, dark=True):
    """Three line graphs: execution time, speedup, efficiency."""
    bg, fg, grid = ("#111827", "#cbd5e1", "#293548") if dark else ("white", "#1f2937", "#e5e7eb")
    fig.clear()
    fig.patch.set_facecolor(bg)
    axes = fig.subplots(1, 3)
    p = [r.cores for r in rows]
    specs = [
        ("Execution time", "seconds", [r.seconds for r in rows], "#38bdf8", None, "{:.2f}s"),
        ("Speedup  S = T1 / Tp", "speedup (x)", [r.speedup for r in rows], "#34d399", p, "{:.2f}x"),
        ("Efficiency  E = S / p", "efficiency (%)", [r.efficiency * 100 for r in rows], "#f59e0b",
         [100] * len(p), "{:.0f}%"),
    ]
    for ax, (title, ylabel, ys, color, ideal, fmt) in zip(axes, specs):
        ax.set_facecolor(bg)
        ax.set_title(title, color=fg, fontsize=10, pad=10)
        ax.set_xlabel("cores (p)", color=fg, fontsize=9)
        ax.set_ylabel(ylabel, color=fg, fontsize=9)
        ax.tick_params(colors=fg, labelsize=8)
        ax.grid(color=grid, linewidth=.7)
        for s in ax.spines.values():
            s.set_color(grid)
        if not rows:
            continue
        if ideal:
            ax.plot(p, ideal, "--", color="#64748b", linewidth=1, label="ideal")
        ax.plot(p, ys, "-o", color=color, linewidth=2, label="measured")
        for x, y in zip(p, ys):
            ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 8),
                        ha="center", color=fg, fontsize=8)
        ax.set_xticks(p)
        ax.margins(x=.18, y=.28)
        ax.set_ylim(bottom=0)
        if ideal:
            ax.legend(fontsize=7, facecolor=bg, edgecolor=grid, labelcolor=fg)
    fig.tight_layout(pad=1.6)


def export(rows, folder, workload):
    """Write results CSV, graph PNG and a markdown analysis report."""
    from matplotlib.figure import Figure
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "benchmark_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cores_p", "time_Tp_seconds", "speedup_S", "efficiency_E", "checksum"])
        for r in rows:
            w.writerow([r.cores, f"{r.seconds:.4f}", f"{r.speedup:.4f}", f"{r.efficiency:.4f}", r.checksum])
    fig = Figure(figsize=(13, 4), dpi=130)
    draw(fig, rows, dark=False)
    fig.savefig(out / "benchmark_graphs.png")
    best = max(rows, key=lambda r: r.speedup)
    same = len({r.checksum for r in rows}) == 1
    lines = [
        "# Benchmark Analysis Report", "",
        f"- Date: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Workload: {workload}",
        f"- OS: {platform.system()} {platform.release()}",
        f"- Python: {platform.python_version()}",
        f"- CPU: {psutil.cpu_count(False) or '?'} physical / {psutil.cpu_count()} logical cores",
        f"- RAM: {psutil.virtual_memory().total / GB:.1f} GB", "",
        "| Cores (p) | Time Tp (s) | Speedup S = T1/Tp | Efficiency E = S/p |",
        "|---:|---:|---:|---:|",
        *[f"| {r.cores} | {r.seconds:.2f} | {r.speedup:.2f}x | {r.efficiency:.1%} |" for r in rows],
        "", "![Benchmark graphs](benchmark_graphs.png)", "", "## Findings", "",
        f"- Best measured speedup: **{best.speedup:.2f}x at p = {best.cores}** "
        f"(efficiency {best.efficiency:.1%}).",
        f"- Output checksums across all core counts {'are identical' if same else 'DIFFER'}"
        + (", so the parallel result matches the single-core result." if same else "."),
    ]
    over = [r.cores for r in rows if r.cores > psutil.cpu_count()]
    if over:
        lines.append(f"- p = {over} is more than the {psutil.cpu_count()} logical cores on this machine "
                     "(oversubscribed). Processes time-share the same cores, so no further speedup is expected.")
    lines.append("- Efficiency normally falls as p grows: serial work (Amdahl's law), shared memory "
                 "bandwidth, hyper-threading, scheduling and load imbalance all take a share.")
    (out / "BENCHMARK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["images", "matrix"], default="images")
    ap.add_argument("--items", type=int, default=500)
    ap.add_argument("--resolution", choices=list(RESOLUTIONS), default="1920 x 1080 (Full HD)")
    ap.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--ram-gb", type=float, default=8)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    eng = ParallelEngine()
    try:
        print(f"Loading {a.items} items into shared memory ...", flush=True)
        eng.prepare(a.kind, a.items, a.resolution, a.ram_gb * GB, os.cpu_count())
        suite = BenchmarkSuite(eng)
        rows = suite.run(a.cores, a.repeats, on_status=lambda s: print(s, flush=True),
                         on_row=lambda r, _: print(f"  p={r.cores}  Tp={r.seconds:7.2f}s  "
                                                   f"S={r.speedup:5.2f}x  E={r.efficiency:6.1%}", flush=True))
        label = f"{a.items} images at {a.resolution}" if a.kind == "images" else f"{a.items:,} x 256 matrix"
        print("Saved to", export(rows, a.out, label).resolve())
    finally:
        eng.release_all()
