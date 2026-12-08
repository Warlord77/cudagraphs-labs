"""Lab 3b: capture the workload into a CUDA Graph, step by step.

The four steps, in the order PyTorch requires them:

  1. Allocate static input buffers (graph replay reuses their addresses).
  2. Warm up on a side stream (lets cuBLAS/allocator do one-time setup
     *outside* the capture, so it isn't recorded).
  3. Capture: run the workload once inside `torch.cuda.graph(g)`.
     Nothing executes for real; the kernels are recorded.
  4. Replay: copy new data into the static inputs, call g.replay(),
     read the static output.

This script also proves replay is correct by comparing against eager.

    python labs/03_cuda_graphs/graph_capture.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.common import banner, import_torch, print_environment, require_cuda  # noqa: E402

from workload import SIZES, make_inputs, workload  # noqa: E402

torch = import_torch()


def capture(buf: dict, num_ops: int, warmup_iters: int = 3, pool=None):
    """Return (graph, static_output, capture_time_ms). Reused by graph_replay.py."""
    # Step 2: warm up on a side stream.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warmup_iters):
            workload(buf, num_ops)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    # Step 3: capture.
    g = torch.cuda.CUDAGraph()
    t0 = time.perf_counter()
    with torch.cuda.graph(g, pool=pool):
        static_out = workload(buf, num_ops)
    torch.cuda.synchronize()
    capture_ms = (time.perf_counter() - t0) * 1000
    return g, static_out, capture_ms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=SIZES, default="small")
    p.add_argument("--ops", type=int, default=30)
    args = p.parse_args()

    require_cuda("Lab 3b")
    print_environment()

    banner("Step 1: static input buffers")
    buf = make_inputs(SIZES[args.size])
    print(f"x at address {buf['x'].data_ptr():#x}, y at {buf['y'].data_ptr():#x}")

    banner("Steps 2-3: warm up, then capture")
    g, static_out, capture_ms = capture(buf, args.ops)
    print(f"captured {args.ops} ops in {capture_ms:.2f} ms")
    print(f"static output lives at {static_out.data_ptr():#x}; every replay overwrites it")

    banner("Step 4: replay with new data, check against eager")
    for trial in range(3):
        new_x = torch.randn_like(buf["x"])
        new_y = torch.randn_like(buf["y"])
        buf["x"].copy_(new_x)          # copy INTO the static buffer, never rebind it
        buf["y"].copy_(new_y)
        g.replay()
        expected = workload({"x": new_x, "y": new_y}, args.ops)
        ok = torch.allclose(static_out, expected)
        print(f"trial {trial}: replay matches eager -> {ok}")

    banner("The classic mistake")
    print("buf['x'] = torch.randn(...)  # rebinding the Python name")
    print("The graph still reads the OLD address, so replay silently uses stale data.")
    stale = torch.randn_like(buf["x"])
    old_out = static_out.clone()
    buf_wrong = dict(buf)
    buf_wrong["x"] = stale                  # what people accidentally do
    g.replay()
    print(f"output changed after 'updating' x the wrong way? {not torch.equal(old_out, static_out)}")
    print("(False: the graph never saw the new tensor.)")
    print("\nNext: python labs/03_cuda_graphs/graph_replay.py")


if __name__ == "__main__":
    main()
