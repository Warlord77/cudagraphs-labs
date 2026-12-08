"""Lab 3a: the baseline. Run the workload the normal (eager) way.

Every call walks the Python loop again, and every op goes through PyTorch's
dispatcher and the CUDA driver before a kernel reaches the GPU.

    python labs/03_cuda_graphs/eager_execution.py --size small --ops 30
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.common import banner, env_flag, import_torch, print_environment, require_cuda, time_cuda  # noqa: E402

from workload import SIZES, make_inputs, workload  # noqa: E402

torch = import_torch()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=SIZES, default="small")
    p.add_argument("--ops", type=int, default=30)
    args = p.parse_args()

    require_cuda("Lab 3a")
    print_environment()
    buf = make_inputs(SIZES[args.size])

    banner(f"Eager: {args.ops} ops on {SIZES[args.size]:,} elements")
    stats = time_cuda(lambda: workload(buf, args.ops), iters=env_flag("ITERS", 200))
    print(stats)
    print(f"~{stats.median_us / args.ops:.2f} us per op")
    print("\nNext: python labs/03_cuda_graphs/graph_capture.py")


if __name__ == "__main__":
    main()
