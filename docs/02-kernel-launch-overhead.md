# 02 · Kernel launch overhead

> Lab: `python labs/02_launch_overhead/benchmark_launch_overhead.py`

Every kernel launch costs the CPU a fixed amount of time, regardless of how much work the kernel does. For big kernels that cost hides behind GPU execution. For small ones it *is* the runtime.

## The experiment

Do the same total arithmetic two ways:

- **A:** `N` kernels, each scaling a 1,024-element tensor
- **B:** one kernel scaling an `N × 1,024`-element tensor

If only GPU work mattered, A and B would take about the same time. In practice A grows linearly with `N` while B barely moves. Divide A's time by `N` and you get a constant: **the per-launch cost on your machine** (typically single-digit microseconds through PyTorch's eager path).

## Where this bites in real systems

An LLM decode step processes one token per request. For a small or medium model, each layer runs roughly a dozen kernels (norms, projections, attention, activation, residual adds), and there are dozens of layers. That's **hundreds of small launches per generated token**, each started from Python.

At small batch sizes those kernels finish faster than Python can submit the next one. The GPU is mostly idle, and the step's latency is set by the CPU. Lab 5b shows this directly: eager decode latency barely changes from batch 1 to batch 16, because the GPU isn't the bottleneck.

## Ways out

| Approach | Idea |
|---|---|
| Bigger kernels | Batch more requests so each kernel does more work |
| Kernel fusion | Combine several ops into one kernel (`torch.compile`, hand-written fused kernels) |
| **CUDA Graphs** | Record the whole sequence of launches once, then submit it with one call |

These stack. vLLM uses all three. This repo focuses on the third.
