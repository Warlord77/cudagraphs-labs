"""Turn the CSVs the labs write into charts, and roll them into one summary CSV.

Reads benchmarks/results/*.csv (written by Labs 2-5) and writes:
  benchmarks/plots/*.png
  benchmarks/benchmark_results.csv   (every row from every lab, one file)

Charts are only drawn for results that exist, so run whichever labs you like.

    python benchmarks/plot_results.py
    python benchmarks/plot_results.py --results-dir path/to/other/run
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
EAGER, GRAPH = "#9ca3af", "#2563eb"
SHARED, SEPARATE = "#2563eb", "#ea580c"

plt.rcParams.update({
    "figure.dpi": 120, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "axes.titleweight": "bold", "axes.titlesize": 13,
})


def show(p: Path) -> str:
    try:
        return str(p.relative_to(HERE.parent))
    except ValueError:
        return str(p)


def load(results: Path, name: str) -> list[dict]:
    p = results / f"{name}.csv"
    if not p.exists():
        return []
    with p.open() as f:
        return list(csv.DictReader(f))


def gpu_label(rows: list[dict]) -> str:
    r = rows[0]
    return f"{r.get('gpu', '?')} · torch {r.get('torch', '?')} · CUDA {r.get('cuda', '?')}"


def finish(fig, ax, rows, out: Path, note: str = "median latency; lower is better"):
    fig.text(0.01, 0.01, f"{gpu_label(rows)}  |  {note}", fontsize=8, color="#6b7280")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {show(out)}")


# --------------------------------------------------------------------------- #

def plot_eager_vs_graph(rows, out_dir):
    if not rows:
        return
    ops_values = sorted({int(r["num_ops"]) for r in rows})
    pick = 30 if 30 in ops_values else ops_values[len(ops_values) // 2]
    sizes = [s for s in ("small", "medium", "large") if any(r["size"] == s for r in rows)]
    med = {(r["size"], r["mode"]): float(r["median_us"]) for r in rows if int(r["num_ops"]) == pick}

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(sizes))
    w = 0.38
    for off, mode, color in ((-w / 2, "eager", EAGER), (w / 2, "graph", GRAPH)):
        vals = [med.get((s, mode), 0) for s in sizes]
        bars = ax.bar([i + off for i in x], vals, w, label="Eager" if mode == "eager" else "CUDA Graph", color=color)
        ax.bar_label(bars, fmt="%.0f", fontsize=9, padding=2)
    ticks = []
    for s in sizes:
        e, g = med.get((s, "eager")), med.get((s, "graph"))
        ticks.append(f"{s} tensors\n{e / g:.1f}x faster" if e and g else f"{s} tensors")
    ax.set_xticks(list(x), ticks)
    ax.set_ylabel("latency per call (µs)")
    ax.set_title(f"Eager vs CUDA Graph replay ({pick} ops per call)")
    ax.legend(frameon=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    finish(fig, ax, rows, out_dir / "eager_vs_graph.png")


def plot_latency_vs_ops(rows, out_dir):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for size, style in (("small", "-"), ("medium", "--"), ("large", ":")):
        for mode, color in (("eager", EAGER), ("graph", GRAPH)):
            pts = sorted((int(r["num_ops"]), float(r["median_us"])) for r in rows
                         if r["size"] == size and r["mode"] == mode)
            if pts:
                ax.plot(*zip(*pts), style, marker="o", color=color, label=f"{size} · {mode}")
    ax.set_xlabel("ops per call")
    ax.set_ylabel("latency (µs)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Latency vs number of operations")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    finish(fig, ax, rows, out_dir / "latency_vs_ops.png")


def plot_capture_vs_replay(rows, out_dir):
    g = [r for r in rows if r["mode"] == "graph" and r.get("capture_ms")]
    if not g:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{r['size']}\n{r['num_ops']} ops" for r in g]
    cap = [float(r["capture_ms"]) * 1000 for r in g]
    rep = [float(r["median_us"]) for r in g]
    x = range(len(g))
    ax.bar([i - 0.2 for i in x], cap, 0.4, label="capture (once)", color="#ea580c")
    ax.bar([i + 0.2 for i in x], rep, 0.4, label="replay (every call)", color=GRAPH)
    ax.set_yscale("log")
    ax.set_xticks(list(x), labels, fontsize=8)
    ax.set_ylabel("µs (log scale)")
    ax.set_title("Graph capture time vs replay time")
    ax.legend(frameon=False)
    finish(fig, ax, rows, out_dir / "capture_vs_replay.png", "capture is paid once at startup")


def plot_batch_latency(bucket_rows, decode_rows, out_dir):
    series = [("graph_buckets", [r for r in bucket_rows if r["experiment"] == "batch_latency"]),
              ("decode", decode_rows)]
    series = [(n, rs) for n, rs in series if rs]
    if not series:
        return
    fig, axes = plt.subplots(1, len(series), figsize=(6 * len(series), 4.5), squeeze=False)
    for ax, (name, rs) in zip(axes[0], series):
        for mode, color in (("eager", EAGER), ("graph", GRAPH)):
            pts = sorted((int(r["batch_size"]), float(r["median_us"])) for r in rs if r["mode"] == mode)
            ax.plot(*zip(*pts), marker="o", color=color, label="Eager" if mode == "eager" else "CUDA Graph (bucketed)")
        ax.set_xlabel("batch size")
        ax.set_ylabel("latency per step (µs)")
        ax.set_title("MLP (Lab 4b)" if name == "graph_buckets" else "Toy LLM decode step (Lab 5b)")
        ax.legend(frameon=False)
        ax.set_ylim(bottom=0)
    finish(fig, axes[0][0], series[0][1], out_dir / "latency_vs_batch.png")


def plot_memory(bucket_rows, out_dir):
    rows = [r for r in bucket_rows if r["experiment"] == "graph_memory"]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for pool, color in (("shared", SHARED), ("separate", SEPARATE)):
        pts = sorted((int(r["num_graphs"]), float(r["reserved_mb"])) for r in rows if r["pool"] == pool)
        if pts:
            ax.plot(*zip(*pts), marker="o", color=color, label=f"{pool} memory pool")
    ax.set_xlabel("graphs captured (largest batch first)")
    ax.set_ylabel("extra GPU memory reserved (MB)")
    ax.set_title("Graph memory as captured shapes increase")
    ax.legend(frameon=False)
    ax.set_ylim(bottom=0)
    finish(fig, ax, rows, out_dir / "memory_vs_graphs.png", "torch.cuda.memory_reserved delta")


def plot_launch_overhead(rows, out_dir):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for variant, color, label in (("many_small", "#ea580c", "N tiny kernels"),
                                  ("one_large", GRAPH, "1 kernel, same total work")):
        pts = sorted((int(r["num_ops"]), float(r["median_us"])) for r in rows if r["variant"] == variant)
        ax.plot(*zip(*pts), marker="o", color=color, label=label)
    ax.set_xlabel("N (ops)")
    ax.set_ylabel("latency (µs)")
    ax.set_title("Kernel launch overhead")
    ax.legend(frameon=False)
    finish(fig, ax, rows, out_dir / "launch_overhead.png")


def plot_prefill(rows, out_dir):
    if not rows:
        return
    lens = sorted({int(r["prompt_len"]) for r in rows})
    med = {(int(r["prompt_len"]), r["mode"]): float(r["median_us"]) for r in rows}
    speedup = [med[(s, "eager")] / med[(s, "graph")] for s in lens]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(lens, speedup, marker="o", color=GRAPH)
    ax.axhline(1, color="#6b7280", lw=1, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("graph speedup over eager (x)")
    ax.set_title("Prefill: graph speedup shrinks as prompts grow")
    finish(fig, ax, rows, out_dir / "prefill_speedup.png", "higher is better")


def combine(results: Path, out: Path) -> None:
    rows = []
    for p in sorted(results.glob("*.csv")):
        if p.name == "batch_trace.csv":
            continue
        with p.open() as f:
            for r in csv.DictReader(f):
                rows.append({"source": p.stem, **r})
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {show(out)} ({len(rows)} rows)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=HERE / "results")
    p.add_argument("--out-dir", type=Path, default=HERE / "plots")
    p.add_argument("--combined", type=Path, default=HERE / "benchmark_results.csv")
    args = p.parse_args()

    if not args.results_dir.exists() or not any(args.results_dir.glob("*.csv")):
        print(f"No results in {args.results_dir}. Run some labs on a GPU first, e.g.\n"
              "  python labs/03_cuda_graphs/graph_replay.py")
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    r = args.results_dir
    print("Charts:")
    evg = load(r, "eager_vs_graph")
    buckets = load(r, "graph_buckets")
    plot_eager_vs_graph(evg, args.out_dir)
    plot_latency_vs_ops(evg, args.out_dir)
    plot_capture_vs_replay(evg, args.out_dir)
    plot_batch_latency(buckets, load(r, "decode"), args.out_dir)
    plot_memory(buckets, args.out_dir)
    plot_launch_overhead(load(r, "launch_overhead"), args.out_dir)
    plot_prefill(load(r, "prefill"), args.out_dir)
    combine(r, args.combined)


if __name__ == "__main__":
    main()
