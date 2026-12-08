"""Lab 5a: prefill. Many tokens per request, few launches per token.

A prefill step runs the same ~10 kernels per layer as decode, but each kernel
processes S tokens at once. As S grows, GPU work grows and launch overhead
becomes a rounding error, so a CUDA graph helps less and less.

This lab captures a graph at each prompt length purely to measure that
trend. (Real servers mostly run prefill eagerly or with piecewise graphs,
because prompt lengths vary wildly; see Lab 5c.)

    python labs/05_llm_workload/prefill_simulation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.common import (banner, env_flag, import_torch, print_environment,  # noqa: E402
                         require_cuda, time_cuda, write_csv)

from tiny_llm import build  # noqa: E402

torch = import_torch()
PROMPT_LENGTHS = [1, 8, 32, 128, 512]


@torch.no_grad()
def capture_prefill(model, static_x):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            model.prefill(static_x)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = model.prefill(static_x)
    return g, out


def main() -> None:
    require_cuda("Lab 5a")
    env = print_environment()
    iters = env_flag("ITERS", 100)
    model = build()
    h = model.cfg.hidden

    banner("Prefill: one request, prompt length S (eager vs graph)")
    print(f"{'S':>5} | {'eager med':>10} | {'graph med':>10} | speedup | {'tokens/s eager':>15}")
    rows = []
    for s in PROMPT_LENGTHS:
        x = torch.randn(1, s, h, device="cuda")
        eager = time_cuda(lambda: model.prefill(x), iters=iters)
        g, _ = capture_prefill(model, x)
        graph = time_cuda(g.replay, iters=iters)
        tps = s / (eager.median_us / 1e6)
        print(f"{s:>5} | {eager.median_us:>8.1f}us | {graph.median_us:>8.1f}us | "
              f"{eager.median_us / graph.median_us:>6.2f}x | {tps:>15,.0f}")
        for mode, st in (("eager", eager), ("graph", graph)):
            rows.append({"experiment": "prefill", "prompt_len": s, "mode": mode, **st.row()})
        del g

    print("\nThe speedup shrinks as S grows: prefill is compute-bound, so the GPU is busy")
    print("and the CPU's launch time hides behind it. Also, every new S would need its own")
    print("graph, and prompt lengths are almost never the same twice.")
    write_csv("prefill", rows, env)
    print("Next: python labs/05_llm_workload/decode_simulation.py")


if __name__ == "__main__":
    main()
