"""Lab 2: expose kernel launch overhead.

Same total amount of arithmetic, two ways:
  A) N tiny kernels, each touching a small tensor   (launch-bound)
  B) a few big kernels touching one large tensor     (compute/bandwidth-bound)

If GPU time were all that mattered, A and B would cost about the same.
They don't: every launch costs the CPU a few microseconds, and with tiny
kernels the GPU sits idle waiting for the next one.

    python labs/02_launch_overhead/benchmark_launch_overhead.py
    ITERS=50 python labs/02_launch_overhead/benchmark_launch_overhead.py   # quicker
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.common import (banner, env_flag, import_torch, print_environment,  # noqa: E402
                         require_cuda, time_cuda, write_csv)

torch = import_torch()

ELEMENTS_PER_OP = 1024          # tiny: far too little work to keep a GPU busy
OP_COUNTS = [1, 10, 50, 100, 250, 500, 1000]


def many_small(n_ops: int):
    x = torch.randn(ELEMENTS_PER_OP, device="cuda")

    def fn():
        y = x
        for _ in range(n_ops):
            y = y * 1.0001          # one kernel launch per iteration
        return y
    return fn


def few_large(n_ops: int):
    # Same total element-ops as many_small(n_ops), done in a single kernel.
    x = torch.randn(ELEMENTS_PER_OP * n_ops, device="cuda")

    def fn():
        return x * 1.0001
    return fn


def main() -> None:
    require_cuda("Lab 2")
    env = print_environment()
    iters = env_flag("ITERS", 200)

    banner("Kernel launch overhead: N tiny kernels vs 1 kernel with the same work")
    print(f"{'ops':>6} | {'N tiny kernels':>16} | {'1 big kernel':>14} | {'us per tiny op':>14} | slowdown")
    print("-" * 72)
    rows = []
    for n in OP_COUNTS:
        small = time_cuda(many_small(n), iters=iters)
        large = time_cuda(few_large(n), iters=iters)
        per_op = small.median_us / n
        print(f"{n:>6} | {small.median_us:>13.1f} us | {large.median_us:>11.1f} us | "
              f"{per_op:>11.2f} us | {small.median_us / large.median_us:6.1f}x")
        rows.append({"experiment": "launch_overhead", "num_ops": n, "variant": "many_small",
                     **small.row()})
        rows.append({"experiment": "launch_overhead", "num_ops": n, "variant": "one_large",
                     **large.row()})

    print("\nRead it like this:")
    print("  - 'us per tiny op' settles at a constant: that's the per-launch cost on this machine.")
    print("  - The single big kernel barely grows: the GPU has spare capacity the tiny ones never use.")
    print("  - A decode step of a small LLM launches hundreds of small kernels. Same problem.")
    write_csv("launch_overhead", rows, env)
    print("Next: python labs/03_cuda_graphs/graph_replay.py")


if __name__ == "__main__":
    main()
