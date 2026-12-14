"""Lab 4b: graph buckets. Capture a handful of sizes, pad every batch up to one.

Part 1 (CPU, runs anywhere): bucket selection and how much padding it costs.
Part 2 (GPU): capture all buckets largest-first into one shared memory pool,
then measure:
  - eager vs bucketed-graph latency across batch sizes 1..max
  - capture time per bucket
  - GPU memory as the number of captured graphs grows (shared vs separate pools)

    python labs/04_dynamic_shapes/graph_buckets.py --cpu-only   # Part 1 only
    python labs/04_dynamic_shapes/graph_buckets.py
"""
from __future__ import annotations

import argparse
import bisect
import gc
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# --------------------------------------------------------------------------- #
# Part 1: pure bucket logic (no torch needed)
# --------------------------------------------------------------------------- #

def make_capture_sizes(max_size: int) -> list[int]:
    """1, 2, 4, then every multiple of 8 up to max_size.

    Same shape as the default list in vLLM (which switches to steps of 16
    past 256) and in inferlite. Small sizes are dense because decode batches
    are often small and padding 3 -> 8 would waste most of the step.
    """
    sizes = [s for s in (1, 2, 4) if s <= max_size]
    sizes += list(range(8, max_size + 1, 8))
    return sizes


def pick_bucket(n: int, sizes: list[int]) -> int | None:
    """Smallest captured size >= n, or None if n is bigger than every bucket (-> eager)."""
    i = bisect.bisect_left(sizes, n)
    return sizes[i] if i < len(sizes) else None


def padding_report(batch_sizes: list[int], sizes: list[int]) -> dict:
    real = padded = eager = 0
    for n in batch_sizes:
        b = pick_bucket(n, sizes)
        if b is None:
            eager += 1
            continue
        real += n
        padded += b - n
    return {
        "batches": len(batch_sizes),
        "eager_fallbacks": eager,
        "padding_rows": padded,
        "waste_pct": 100 * padded / max(1, real + padded),
    }


def cpu_part(max_size: int) -> None:
    from labs.common import banner
    sizes = make_capture_sizes(max_size)
    banner("Part 1: bucket selection (CPU)")
    print(f"capture sizes ({len(sizes)} graphs): {sizes}")
    for n in (1, 3, 5, 13, 17, max_size, max_size + 1):
        b = pick_bucket(n, sizes)
        print(f"  batch {n:>3} -> {('graph ' + str(b)) if b else 'EAGER (bigger than every bucket)':<34}"
              f"{'' if not b else f'padding {b - n}'}")

    random.seed(0)
    traffic = [random.randint(1, max_size) for _ in range(10_000)]
    print("\nPadding cost on 10,000 random batch sizes (uniform 1..max):")
    for label, s in [("powers of 2", [x for x in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if x <= max_size]),
                     ("1,2,4 + every 8", sizes),
                     ("every size", list(range(1, max_size + 1)))]:
        r = padding_report(traffic, s)
        print(f"  {label:<16} {len(s):>3} graphs  -> {r['waste_pct']:5.1f}% of computed rows are padding")
    print("More graphs = less padding but more capture time and memory. Part 2 measures that side.")


# --------------------------------------------------------------------------- #
# Part 2: real CUDA graphs per bucket
# --------------------------------------------------------------------------- #

HIDDEN = 1024
N_LAYERS = 8   # enough small kernels per step to make launch overhead visible


def gpu_part(max_size: int) -> None:
    from labs.common import banner, env_flag, import_torch, print_environment, time_cuda, write_csv
    torch = import_torch()
    env = print_environment()
    iters = env_flag("ITERS", 200)

    torch.manual_seed(0)
    layers = []
    for _ in range(N_LAYERS):
        layers += [torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.LayerNorm(HIDDEN), torch.nn.GELU()]
    model = torch.nn.Sequential(*layers).cuda().eval()
    sizes = make_capture_sizes(max_size)

    class BucketedRunner:
        """Capture one graph per bucket, largest first, into one shared pool."""

        def __init__(self, shared_pool: bool = True):
            self.graphs, self.inputs, self.outputs, self.capture_ms = {}, {}, {}, {}
            self.pool = torch.cuda.graph_pool_handle() if shared_pool else None
            self.static_in = torch.zeros(max(sizes), HIDDEN, device="cuda")

        @torch.no_grad()
        def capture_all(self, on_each=None):
            side = torch.cuda.Stream()
            for b in sorted(sizes, reverse=True):          # largest first
                x = self.static_in[:b]                       # every graph views one buffer
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(2):
                        model(x)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                t0 = time.perf_counter()
                with torch.cuda.graph(g, pool=self.pool):
                    self.outputs[b] = model(x)
                torch.cuda.synchronize()
                self.capture_ms[b] = (time.perf_counter() - t0) * 1000
                self.graphs[b] = g
                if on_each:
                    on_each(len(self.graphs))

        @torch.no_grad()
        def __call__(self, x):
            n = x.shape[0]
            b = pick_bucket(n, sizes)
            if b is None:
                return model(x)                               # eager fallback
            self.static_in[:n].copy_(x)
            self.static_in[n:b].zero_()                       # padding rows
            self.graphs[b].replay()
            return self.outputs[b][:n]

    # --- memory vs number of graphs, shared vs separate pools
    banner("Graph memory as buckets are added")
    rows = []
    # The first capture in a process pays one-off costs (cuBLAS workspace, allocator
    # setup). Pay them on a throwaway run so neither measured config absorbs them.
    warm = BucketedRunner(shared_pool=False)
    warm.capture_all()
    del warm
    gc.collect()
    final_mb = {}
    for shared in (False, True):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_reserved()
        mem_rows = []

        def record(k, shared=shared, base=base, mem_rows=mem_rows):
            mb = (torch.cuda.memory_reserved() - base) / 2**20
            mem_rows.append({"experiment": "graph_memory", "pool": "shared" if shared else "separate",
                             "num_graphs": k, "reserved_mb": round(mb, 2)})
        r = BucketedRunner(shared_pool=shared)
        r.capture_all(on_each=record)
        rows += mem_rows
        final_mb[shared] = mem_rows[-1]["reserved_mb"]
        print(f"{'shared pool' if shared else 'separate pools':<15} {len(sizes)} graphs -> "
              f"{final_mb[shared]:.1f} MB extra reserved")
        if shared:
            runner = r
        else:
            del r
    if final_mb[True] < final_mb[False]:
        print(f"Largest-first into one pool saved {final_mb[False] - final_mb[True]:.1f} MB here: "
              "smaller graphs reuse the biggest graph's workspace.")
    else:
        print("The shared pool did not save memory on this run. The allocator reserves in large "
              "blocks, so with small activations the difference can vanish into rounding.")

    banner("Capture time per bucket")
    for b in sorted(runner.capture_ms):
        rows.append({"experiment": "capture_time", "batch_size": b,
                     "capture_ms": round(runner.capture_ms[b], 3)})
    total = sum(runner.capture_ms.values())
    print(f"total {total:.0f} ms for {len(sizes)} graphs (this is server startup time)")

    banner("Latency vs batch size: eager vs bucketed graph")
    print(f"{'batch':>6} {'bucket':>7} | {'eager med':>10} | {'graph med':>10} | speedup | correct")
    for n in [1, 2, 3, 5, 8, 13, 16, 24, 31, 48, max_size]:
        if n > max_size:
            continue
        x = torch.randn(n, HIDDEN, device="cuda")
        with torch.no_grad():
            eager = time_cuda(lambda: model(x), iters=iters)
            graph = time_cuda(lambda: runner(x), iters=iters)
            ok = torch.allclose(runner(x), model(x), atol=1e-4)
        b = pick_bucket(n, sizes)
        print(f"{n:>6} {b:>7} | {eager.median_us:>8.1f}us | {graph.median_us:>8.1f}us | "
              f"{eager.median_us / graph.median_us:>6.2f}x | {ok}")
        for mode, s in (("eager", eager), ("graph", graph)):
            rows.append({"experiment": "batch_latency", "batch_size": n, "bucket": b,
                         "mode": mode, **s.row()})
    print("Batch 13 pays for 16 rows; batch 31 pays for 32. Padding is cheap next to the launches saved.")

    write_csv("graph_buckets", rows, env)
    print("Next: python labs/05_llm_workload/decode_simulation.py")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-size", type=int, default=64)
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()

    cpu_part(args.max_size)
    if args.cpu_only:
        return
    from labs.common import require_cuda
    require_cuda("Lab 4b part 2")
    gpu_part(args.max_size)


if __name__ == "__main__":
    main()
