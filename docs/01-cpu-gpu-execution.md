# 01 · How the CPU and GPU cooperate

> Lab: `python labs/01_gpu_basics/tensor_operations.py`

When you write `c = a @ b` with CUDA tensors, Python doesn't multiply anything. It asks PyTorch to **enqueue** a kernel, and control comes back to Python almost immediately. The GPU works through its queue on its own schedule.

```mermaid
sequenceDiagram
    participant Py as Python / PyTorch
    participant RT as CUDA runtime + driver
    participant GPU
    Py->>RT: launch matmul kernel
    RT->>GPU: enqueue on stream
    RT-->>Py: return (microseconds)
    Py->>RT: launch add kernel
    RT->>GPU: enqueue
    GPU-->>GPU: run matmul, then add
    Py->>RT: torch.cuda.synchronize()
    RT-->>Py: returns once the GPU is done
```

## Four words you need

| Term | What it is |
|---|---|
| **Kernel** | One function that runs on the GPU across thousands of threads. Almost every PyTorch op launches at least one. |
| **Launch** | The CPU-side work of submitting a kernel: PyTorch dispatch, argument packing, a driver call. A few microseconds each. |
| **Stream** | An ordered queue of GPU work. Kernels on one stream run in order. Different streams may overlap. |
| **Synchronize** | The CPU waiting for the GPU to finish. Explicit (`torch.cuda.synchronize()`) or hidden (`.item()`, `print(t)`, `.cpu()`, `if t > 0:`). |

## Why this matters for CUDA Graphs

Asynchronous launch is great when kernels are big: while the GPU chews on one matmul, the CPU queues the next, and the GPU never waits. It breaks down when kernels are **tiny**. If a kernel takes 3 µs to run and 5 µs to launch, the GPU spends most of its time idle, waiting for the CPU. That's the gap [doc 02](02-kernel-launch-overhead.md) measures and [doc 03](03-cuda-graph-basics.md) closes.

Two habits to build now, because CUDA Graph capture enforces them:

1. **Never sync inside hot code.** A hidden `.item()` stalls the pipeline, and inside graph capture it's an error.
2. **Time GPU code with CUDA events or after a sync.** Wall-clock time around an async call measures the launch, not the work. `labs/common.py::time_cuda` does this for you.
