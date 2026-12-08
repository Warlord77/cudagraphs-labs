# 03 · CUDA Graph basics

> Labs: `labs/03_cuda_graphs/eager_execution.py`, `graph_capture.py`, `graph_replay.py`

A CUDA Graph is a recording of GPU work. You run your code once in *capture* mode: CUDA records every kernel, its launch parameters and the memory addresses it touches, without executing anything. Afterwards, one `replay()` call submits the whole recording to the GPU.

```mermaid
flowchart LR
    A[Allocate static<br/>input buffers] --> B[Warm up on a<br/>side stream]
    B --> C[Capture<br/>torch.cuda.graph]
    C --> D[Instantiate<br/>executable graph]
    D --> E[Copy new data into<br/>static inputs]
    E --> F[graph.replay]
    F --> G[Read static output]
    G --> E
```

## The PyTorch recipe

```python
static_x = torch.randn(1024, device="cuda")      # 1. static input

s = torch.cuda.Stream()                           # 2. warm up on a side stream
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        f(static_x)
torch.cuda.current_stream().wait_stream(s)

g = torch.cuda.CUDAGraph()                        # 3. capture
with torch.cuda.graph(g):
    static_out = f(static_x)

static_x.copy_(new_data)                          # 4. replay
g.replay()
result = static_out.clone()
```

**Why warm up?** The first call to many ops does one-time setup: cuBLAS picks an algorithm, the caching allocator grabs memory. You want that done *before* capture, not recorded into it.

**Why a side stream?** Capture can't happen on the default stream, and doing the warm-up on a separate stream keeps its work out of anything else in flight.

## The rules (break one and you get garbage or an error)

1. **Same addresses every time.** The graph reads from the exact buffers it was captured with. Update inputs with `static_x.copy_(new)`, never `static_x = new`. Lab 3b demonstrates the silent bug when you rebind.
2. **Same shapes every time.** Grid sizes are baked in. A graph captured at batch 8 only runs batch 8. See [doc 04](04-prefill-vs-decode.md) and Lab 4.
3. **No CPU synchronization during capture.** `.item()`, `print(tensor)`, data-dependent Python branches: all illegal.
4. **No new allocations that depend on data.** Capture-time allocations come from a private memory pool and are reused on every replay.
5. **The output is overwritten by the next replay.** Clone it if you need to keep it.

## When graphs help, and when they don't

Graphs remove **CPU launch overhead** and the jitter between kernels. They don't make any kernel run faster on the GPU. So:

- many small kernels → big win (Lab 3c, `small` rows)
- a few large kernels → little or nothing (Lab 3c, `large` rows)
- capture has a one-off cost; Lab 3c prints how many replays it takes to pay it back

Measure on your hardware. Don't assume.
