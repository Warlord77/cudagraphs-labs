"""Lab 5b: decode. One token per request, the shape CUDA graphs were made for.

Every request in a decode step contributes exactly one token, so the step's
shape is fully described by one number: the batch size. Capture one graph
per bucket (1, 2, 4, 8, 16, ...) and every decode step can replay one.

Measures eager vs bucketed-graph decode latency and tokens/s per batch size.

    python labs/05_llm_workload/decode_simulation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_dynamic_shapes"))
from labs.common import (banner, env_flag, import_torch, print_environment,  # noqa: E402
                         require_cuda, time_cuda, write_csv)

from graph_buckets import make_capture_sizes, pick_bucket  # noqa: E402
from tiny_llm import build  # noqa: E402

torch = import_torch()


class DecodeGraphRunner:
    """One CUDA graph per decode bucket, sharing static buffers and a memory pool."""

    def __init__(self, model, sizes):
        self.model, self.sizes = model, sizes
        cfg = model.cfg
        self.static_x = torch.zeros(max(sizes), cfg.hidden, device="cuda")
        self.static_lens = torch.zeros(max(sizes), dtype=torch.long, device="cuda")
        self.graphs, self.outs = {}, {}
        pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        with torch.no_grad():
            for b in sorted(sizes, reverse=True):
                x, lens = self.static_x[:b], self.static_lens[:b]
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(2):
                        model.decode(x, lens)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self.outs[b] = model.decode(x, lens)
                self.graphs[b] = g

    def __call__(self, x, seq_lens):
        n = x.shape[0]
        b = pick_bucket(n, self.sizes)
        if b is None:
            return self.model.decode(x, seq_lens)
        self.static_x[:n].copy_(x)
        self.static_lens[:n].copy_(seq_lens)
        self.static_x[n:b].zero_()
        self.static_lens[n:b].zero_()      # padding rows attend to position 0 only
        self.graphs[b].replay()
        return self.outs[b][:n]


def count_kernels(model, cfg) -> int | None:
    """GPU kernels launched by one eager batch-1 decode step, via the profiler."""
    try:
        from torch.profiler import ProfilerActivity, profile
        x = torch.randn(1, cfg.hidden, device="cuda")
        lens = torch.tensor([cfg.max_len // 2], device="cuda")
        with torch.no_grad():
            model.decode(x, lens)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                model.decode(x, lens)
                torch.cuda.synchronize()
        return sum(1 for e in prof.events() if e.device_type.name == "CUDA")
    except Exception:          # profiler unavailable: skip the count, keep the lab running
        return None


def explain(rows, kernels, cfg) -> None:
    """Interpret this run's numbers instead of assuming a particular GPU."""
    med = {(r["batch_size"], r["mode"]): r["median_us"] for r in rows}
    e1, g1 = med[(1, "eager")], med[(1, "graph")]
    e16 = med[(16, "eager")]
    saved = e1 - g1
    print()
    if kernels:
        print(f"One batch-1 decode step launched {kernels} GPU kernels "
              f"(~{kernels / cfg.layers:.0f} per layer x {cfg.layers} layers).")
    print(f"At batch 1 the graph removed {saved:.0f} us of a {e1:.0f} us step "
          f"({saved / e1:.0%} of it was launch overhead).")
    print(f"Eager latency went from {e1:.0f} us at batch 1 to {e16:.0f} us at batch 16 "
          f"({e16 / e1:.1f}x for 16x the tokens).")
    if saved / e1 >= 0.5:
        print("Most of the step was the GPU waiting on the CPU, so the graph gives a large win.")
    else:
        print("Most of the step was real GPU work (the graph time is roughly the GPU's own time),")
        print("so the graph only removes the launch gaps. On this GPU the toy model's fp32 weight")
        print("reads cost more than its launches. A GPU with more memory bandwidth, or a smaller")
        print("model, shifts the balance back toward launch overhead and a bigger speedup.")
    print("Compare with Lab 5a: the gain shrinks there too, as compute per step grows.")


def main() -> None:
    require_cuda("Lab 5b")
    env = print_environment()
    iters = env_flag("ITERS", 200)
    model = build()
    cfg = model.cfg
    sizes = make_capture_sizes(cfg.max_batch)

    banner(f"Capturing {len(sizes)} decode graphs: {sizes}")
    runner = DecodeGraphRunner(model, sizes)

    banner("Decode step latency: eager vs bucketed graph")
    print(f"{'batch':>6} {'bucket':>6} | {'eager med':>10} | {'graph med':>10} | speedup | "
          f"{'tok/s eager':>11} | {'tok/s graph':>11} | correct")
    rows = []
    for n in [1, 2, 4, 8, 13, 16, 32, cfg.max_batch]:
        x = torch.randn(n, cfg.hidden, device="cuda")
        lens = torch.randint(10, cfg.max_len - 2, (n,), device="cuda")
        with torch.no_grad():
            eager = time_cuda(lambda: model.decode(x, lens), iters=iters)
            graph = time_cuda(lambda: runner(x, lens), iters=iters)
            ok = torch.allclose(runner(x, lens), model.decode(x, lens), atol=1e-3)
        b = pick_bucket(n, sizes)
        tps_e, tps_g = n / (eager.median_us / 1e6), n / (graph.median_us / 1e6)
        print(f"{n:>6} {b:>6} | {eager.median_us:>8.1f}us | {graph.median_us:>8.1f}us | "
              f"{eager.median_us / graph.median_us:>6.2f}x | {tps_e:>11,.0f} | {tps_g:>11,.0f} | {ok}")
        for mode, st in (("eager", eager), ("graph", graph)):
            rows.append({"experiment": "decode", "batch_size": n, "bucket": b, "mode": mode, **st.row()})

    explain(rows, count_kernels(model, cfg), cfg)
    write_csv("decode", rows, env)
    print("Next: python labs/05_llm_workload/mixed_batch.py")


if __name__ == "__main__":
    main()
