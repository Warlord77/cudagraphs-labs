"""Lab 4a: why one captured graph can't handle every shape.

A CUDA Graph records kernels with their launch parameters and memory
addresses baked in. Kernel grid sizes depend on tensor shapes, so a graph
captured for batch 8 only ever runs batch 8.

This lab captures a small MLP at batch 8 and then tries batches 8, 5 and 13.

    python labs/04_dynamic_shapes/batch_shapes.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.common import banner, import_torch, print_environment, require_cuda  # noqa: E402

torch = import_torch()
HIDDEN = 1024


def make_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(HIDDEN, 4 * HIDDEN), torch.nn.GELU(),
        torch.nn.Linear(4 * HIDDEN, HIDDEN),
    ).cuda().eval()


@torch.no_grad()
def capture_at(model, batch: int):
    static_in = torch.zeros(batch, HIDDEN, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            model(static_in)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    t0 = time.perf_counter()
    with torch.cuda.graph(g):
        static_out = model(static_in)
    torch.cuda.synchronize()
    return g, static_in, static_out, (time.perf_counter() - t0) * 1000


@torch.no_grad()
def main() -> None:
    require_cuda("Lab 4a")
    print_environment()
    model = make_model()

    banner("Capture once, at batch 8")
    g, static_in, static_out, cap_ms = capture_at(model, 8)
    print(f"static_in shape {tuple(static_in.shape)}, static_out shape {tuple(static_out.shape)}, "
          f"capture {cap_ms:.2f} ms")

    banner("Batch 8: exact match")
    x = torch.randn(8, HIDDEN, device="cuda")
    static_in.copy_(x)
    g.replay()
    print(f"replay == eager: {torch.allclose(static_out, model(x), atol=1e-5)}")

    banner("Batch 13: too big for the captured buffers")
    x13 = torch.randn(13, HIDDEN, device="cuda")
    try:
        static_in.copy_(x13)
    except RuntimeError as e:
        print(f"RuntimeError: {str(e).splitlines()[0]}")
    print("There's no way to make a batch-8 graph process 13 rows. Options:")
    print("  a) run eagerly (slow path)")
    print("  b) capture a new graph for 13 (and 14, 15, ... every size you might see)")
    print("  c) capture a few sizes and pad up to the nearest one   <- what vLLM does")

    banner("Batch 5: fits if you pad")
    x5 = torch.randn(5, HIDDEN, device="cuda")
    static_in.zero_()
    static_in[:5].copy_(x5)          # real rows first, rest is padding
    g.replay()
    out5 = static_out[:5]            # slice the real rows back out
    print(f"padded replay, first 5 rows == eager: {torch.allclose(out5, model(x5), atol=1e-5)}")
    print("The 3 padding rows were computed for nothing. That's the price of bucketing.")
    print("Rows are independent in an MLP, so padding is safe. In attention it is only")
    print("safe if padded tokens are masked out (vLLM/inferlite point them at a null KV block).")

    banner("Why not capture every size?")
    times = []
    for b in range(1, 33):
        *_, ms = capture_at(model, b)
        times.append(ms)
    print(f"capturing 32 separate sizes took {sum(times):.0f} ms total "
          f"(median {sorted(times)[16]:.2f} ms each)")
    print("Real models have ~hundreds of kernels per step and servers run batch sizes up")
    print("to 256-512, so capture time and graph memory add up fast. Lab 4b buckets them.")
    print("\nNext: python labs/04_dynamic_shapes/graph_buckets.py")


if __name__ == "__main__":
    main()
