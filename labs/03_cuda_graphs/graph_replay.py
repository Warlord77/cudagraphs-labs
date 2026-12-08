"""Lab 3c: THE experiment. Eager vs CUDA Graph replay, measured properly.

Sweeps tensor size x number of ops. For every cell it reports median, p90
and p99 latency for both paths, plus the one-off capture cost and how many
replays it takes to pay that back.

Expect:
  - small tensors, many ops   -> graphs win big (launch-bound)
  - large tensors             -> little or no gain (GPU is busy anyway)
  - Don't assume a win; measure. That's the whole point of this lab.

    python labs/03_cuda_graphs/graph_replay.py
    python labs/03_cuda_graphs/graph_replay.py --sizes small medium --ops 10 30 90
    ITERS=50 python labs/03_cuda_graphs/graph_replay.py      # quick run
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.common import (banner, env_flag, import_torch, print_environment,  # noqa: E402
                         require_cuda, time_cuda, write_csv)

from graph_capture import capture  # noqa: E402
from workload import SIZES, make_inputs, workload  # noqa: E402

torch = import_torch()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    p.add_argument("--ops", nargs="+", type=int, default=[3, 30, 90, 300])
    args = p.parse_args()

    require_cuda("Lab 3c")
    env = print_environment()
    iters = env_flag("ITERS", 300)

    banner("Eager vs CUDA Graph replay (median / p99, microseconds)")
    hdr = f"{'size':>7} {'ops':>5} | {'eager med':>10} {'eager p99':>10} | {'graph med':>10} {'graph p99':>10} | {'speedup':>7} | {'capture':>9} | break-even"
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for size_name in args.sizes:
        for n_ops in args.ops:
            buf = make_inputs(SIZES[size_name])
            eager = time_cuda(lambda: workload(buf, n_ops), iters=iters)

            g, _, capture_ms = capture(buf, n_ops)
            graph = time_cuda(g.replay, iters=iters)

            saved_us = eager.median_us - graph.median_us
            breakeven = f"{capture_ms * 1000 / saved_us:,.0f} replays" if saved_us > 0 else "never"
            speedup = eager.median_us / graph.median_us
            print(f"{size_name:>7} {n_ops:>5} | {eager.median_us:>10.1f} {eager.p99_us:>10.1f} | "
                  f"{graph.median_us:>10.1f} {graph.p99_us:>10.1f} | {speedup:>6.2f}x | "
                  f"{capture_ms:>6.2f} ms | {breakeven}")

            common = {"experiment": "eager_vs_graph", "size": size_name,
                      "num_elements": SIZES[size_name], "num_ops": n_ops}
            rows.append({**common, "mode": "eager", **eager.row(), "capture_ms": ""})
            rows.append({**common, "mode": "graph", **graph.row(), "capture_ms": round(capture_ms, 3)})
            del g, buf
            torch.cuda.empty_cache()

    print("\nHow to read this:")
    print("  speedup     eager median / graph median")
    print("  capture     one-off cost to record the graph (paid at startup in a server)")
    print("  break-even  replays needed before capture pays for itself")
    print("  p99         graphs usually tighten the tail too: less CPU jitter between kernels")
    write_csv("eager_vs_graph", rows, env)
    print("Plot it:  python benchmarks/plot_results.py")
    print("Next:     python labs/04_dynamic_shapes/batch_shapes.py")


if __name__ == "__main__":
    main()
