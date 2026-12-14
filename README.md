# cuda-graphs-lab

**Learn how CUDA Graphs cut GPU launch overhead, from a simple PyTorch experiment to a miniature vLLM-style graph dispatcher.**

Six hands-on labs. Each one is a small Python script you can read in a few minutes. Most run in seconds; the core benchmark (`graph_replay.py`) takes about 3 minutes, and the full set about 4 minutes on a GB10. The docs explain the ideas, and the labs let you prove them on your own hardware.

> 📝 Companion article: *[Substack link: add when published]*

---

## The problem in one picture

When PyTorch runs on a GPU, the CPU launches every kernel one at a time. Big kernels hide that cost. Small kernels don't: the GPU finishes each one faster than Python can launch the next, so it sits idle. An LLM decode step is hundreds of small kernels.

```mermaid
flowchart LR
    subgraph Eager
        direction LR
        c1[CPU: launch 1] --> c2[launch 2] --> c3[launch 3] --> cN[... launch N]
    end
    subgraph Graph["CUDA Graph"]
        direction LR
        r[CPU: one replay call] --> k[GPU runs all N kernels back to back]
    end
```

A CUDA Graph records the whole sequence once and replays it with a single call:

```mermaid
flowchart LR
    A[Static buffers] --> B[Warm up] --> C[Capture] --> D[Instantiate] --> E[Copy inputs in] --> F[Replay] --> G[Read output]
    G --> E
```

## The labs

| # | Lab | You'll learn | Needs GPU | Level |
|---|---|---|---|---|
| 1 | [`01_gpu_basics`](labs/01_gpu_basics) | Async launches, streams, hidden syncs | for timings | Beginner |
| 2 | [`02_launch_overhead`](labs/02_launch_overhead) | Measure the per-launch cost on your machine | ✅ | Beginner |
| 3 | [`03_cuda_graphs`](labs/03_cuda_graphs) | Capture, replay, and **eager vs graph benchmark** | ✅ | **Core** |
| 4 | [`04_dynamic_shapes`](labs/04_dynamic_shapes) | Why one graph = one shape; buckets, padding, shared memory pools | Part 2 | Intermediate |
| 5 | [`05_llm_workload`](labs/05_llm_workload) | Prefill vs decode on a toy transformer; scheduler simulation | 5a, 5b | Intermediate |
| 6 | [`06_vllm_dispatch`](labs/06_vllm_dispatch) | A miniature vLLM-style dispatcher: FULL / PIECEWISE / eager | ❌ | Advanced |

Read along: [docs/01](docs/01-cpu-gpu-execution.md) · [02](docs/02-kernel-launch-overhead.md) · [03](docs/03-cuda-graph-basics.md) · [04](docs/04-prefill-vs-decode.md) · [05](docs/05-how-vllm-uses-cuda-graphs.md)

## Quick start

```bash
git clone https://github.com/Warlord77/cuda-graphs-lab.git && cd cuda-graphs-lab
python -m venv .venv && source .venv/bin/activate

# GPU machines: install the CUDA build of torch that matches your driver first,
# e.g. CUDA 13.x (also works on aarch64 / DGX Spark):
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

pytest                                   # 19 CPU tests, under a second

# The core experiment (NVIDIA GPU)
python labs/03_cuda_graphs/graph_replay.py

# Everything else, in order
python labs/01_gpu_basics/tensor_operations.py
python labs/02_launch_overhead/benchmark_launch_overhead.py
python labs/03_cuda_graphs/eager_execution.py
python labs/03_cuda_graphs/graph_capture.py
python labs/04_dynamic_shapes/batch_shapes.py
python labs/04_dynamic_shapes/graph_buckets.py
python labs/05_llm_workload/prefill_simulation.py
python labs/05_llm_workload/decode_simulation.py
python labs/05_llm_workload/mixed_batch.py
python labs/06_vllm_dispatch/dispatch_demo.py --trace

# Charts
python benchmarks/plot_results.py        # -> benchmarks/plots/*.png
```

Set `ITERS=50` in front of any benchmark for a quicker, noisier run.

### No NVIDIA GPU? (e.g. Apple Silicon)

CUDA Graphs are an NVIDIA CUDA feature, so they won't run on MPS or CPU. These parts run anywhere:

```bash
python labs/01_gpu_basics/tensor_operations.py         # CPU walkthrough
python labs/04_dynamic_shapes/graph_buckets.py --cpu-only
python labs/05_llm_workload/mixed_batch.py
python labs/06_vllm_dispatch/dispatch_demo.py --trace
pytest                                                 # 19 CPU tests
```

GPU labs detect a missing GPU and exit with an explanation instead of a stack trace. For the real experiments, any recent NVIDIA GPU works: a cloud instance by the hour is plenty.

## The core experiment: eager vs graph replay

`labs/03_cuda_graphs/graph_replay.py` runs a chain of small elementwise ops on three tensor sizes, with an increasing number of ops, both ways. For each cell it reports:

- **median, p90, p99** latency for eager and graph replay
- **capture time**, the one-off cost of recording the graph
- **break-even**, how many replays it takes for capture to pay for itself

What to expect (verify on your hardware):

- **small tensors, many ops:** graphs win big. The step is all launch overhead.
- **large tensors:** little or no gain. The GPU is busy anyway.
- **p99:** graphs usually tighten the tail, because there's no CPU jitter between kernels.

Don't assume graphs always win. That's the point of measuring.

### One measured run: NVIDIA GB10 (DGX Spark)

The CSVs and charts from this run are in [`benchmarks/results/`](benchmarks/results) and [`benchmarks/plots/`](benchmarks/plots). Your numbers will differ.

| Lab | Result on GB10 |
|---|---|
| 2 · launch overhead | ~3.5 µs per launch; 1,000 tiny kernels take 3,519 µs vs 10.6 µs as one kernel |
| 3 · graph replay, small tensors | 3.5x (30 ops: 107.6 µs eager, 31.1 µs graph); capture pays off after 2–5 replays |
| 3 · graph replay, medium tensors | ~1.6x, and p99 drops (30 ops: 204 µs → 66 µs) |
| 3 · graph replay, large tensors | ~1.0x (0.99–1.01x across runs): the GPU is busy anyway |
| 4 · graph buckets | 11 graphs captured in 8 ms; shared pool 66 MB vs separate pools 86 MB |
| 5a · prefill | 1.25x at S=1, falling to 1.05x at S=512 |
| 5b · decode | 1.05–1.23x. GB10 is weight-read bound on the toy model, so launches are only ~18% of a batch-1 step |
| 6 · dispatch trace | 77.6% FULL, 15.0% PIECEWISE, 7.4% eager; 1.1% padding overhead |

The decode row is the one to read carefully. A graph only removes the time the GPU sits idle waiting for the CPU to launch the next kernel. On GB10 the toy model spends most of a decode step reading ~100 MB of fp32 weights. While the GPU is busy with that, the CPU's 160 launches (~3.5 µs each) mostly overlap with it, so the graph only recovers the 263 µs where the GPU sat waiting: 18% of the step. On a GPU with HBM the weight reads shrink and the same launches dominate. `decode_simulation.py` prints which case your GPU is in.

![Latency vs number of ops, eager vs graph, on GB10](benchmarks/plots/latency_vs_ops.png)

![Graph memory: shared vs separate pools on GB10](benchmarks/plots/memory_vs_graphs.png)

More charts: [launch overhead](benchmarks/plots/launch_overhead.png) · [eager vs graph](benchmarks/plots/eager_vs_graph.png) · [capture vs replay](benchmarks/plots/capture_vs_replay.png) · [latency vs batch](benchmarks/plots/latency_vs_batch.png) · [prefill speedup](benchmarks/plots/prefill_speedup.png)

## The vLLM connection

Lab 6 builds a toy version of the decision vLLM makes on every step:

```
Incoming batch:
  num_tokens = 10
  num_reqs   = 10
  uniform    = True

Available decode graphs:
  [1, 2, 4, 8, 16, 24, 32]

Selected graph:
  16 requests (6 padding rows)

Execution:
  CUDA Graph replay (full)
```

```mermaid
flowchart TD
    D["BatchDescriptor"] --> U{"Uniform decode?"}
    U -- yes --> A{"Attention backend supports<br/>full graph?"}
    A -- yes --> FULL["FULL graph, pad requests"]
    U -- no --> T{"Tokens fit a captured size?"}
    A -- no --> T
    T -- yes --> PW["PIECEWISE: graphs around eager attention"]
    T -- no --> EAGER["Eager fallback"]
```

Feed it the scheduler trace from Lab 5c and it reports how many steps get a full graph, piecewise graphs or eager execution, how many graphs it captured, and how much padding that cost. [docs/05](docs/05-how-vllm-uses-cuda-graphs.md) maps each piece to the real vLLM design.

## What this project implements vs simulates

| Implemented for real (runs on a GPU) | Simulated (CPU logic only) |
|---|---|
| CUDA Graph capture and replay with PyTorch | vLLM's dispatcher (Lab 6 is a teaching model) |
| Eager vs graph benchmarks with CUDA events | Continuous-batching scheduler (Lab 5c) |
| Per-bucket graphs, padding, shared memory pools | Attention-backend capability levels |
| A toy transformer with a capture-safe KV-cache decode | Piecewise graphs (modelled as a decision, not captured) |

The toy model has random weights and no tokenizer. It exists to make the *shape* of LLM work real, not to generate text.

## Benchmark methodology

- Timing uses CUDA events around each call, after a warm-up. One sample = CPU submission + GPU execution of one call (`labs/common.py::time_cuda`).
- Every benchmark reports median, p90 and p99 over 100–300 samples (override with `ITERS`).
- Results go to `benchmarks/results/*.csv`, tagged with GPU name, PyTorch and CUDA versions. `plot_results.py` charts them and rolls them into `benchmarks/benchmark_results.csv`.
- The committed results come from one GB10 run (table above). Treat them as one data point, not a benchmark of the GPU. Commit your own `benchmarks/results/` and `benchmarks/plots/` to publish another run.

### Tested versions

| Component | Version | What was tested |
|---|---|---|
| Python | 3.12 | all |
| PyTorch | 2.15 (CPU build, macOS arm64) | CPU paths, test suite, plotting |
| NVIDIA GPU run | NVIDIA GB10 (DGX Spark, aarch64), driver 580.178.04, CUDA 13.0, PyTorch 2.14.1+cu130, Python 3.12.3 | All labs, test suite, plotting |

## Repository layout

```
cuda-graphs-lab/
├── docs/                     concepts, one file per stage
├── labs/
│   ├── common.py             timing, stats, CSV, GPU checks
│   ├── 01_gpu_basics/
│   ├── 02_launch_overhead/
│   ├── 03_cuda_graphs/       eager_execution, graph_capture, graph_replay, workload
│   ├── 04_dynamic_shapes/    batch_shapes, graph_buckets
│   ├── 05_llm_workload/      tiny_llm, prefill_/decode_simulation, mixed_batch
│   └── 06_vllm_dispatch/     batch_descriptor, graph_manager, dispatch_demo
├── benchmarks/               results/ (CSVs), plots/ (PNGs), plot_results.py, benchmark_results.csv
├── diagrams/                 Mermaid sources
└── tests/                    CPU-only tests
```

## Roadmap

| Milestone | Deliverable | Status |
|---|---|---|
| 1 | GPU execution and launch overhead experiments | done, run on GB10 |
| 2 | CUDA Graph capture/replay benchmark | done, run on GB10 |
| 3 | Charts and reproducible benchmark instructions | done |
| 4 | Dynamic shapes and graph buckets | done, run on GB10 |
| 5 | Prefill/decode simulation | done, run on GB10 |
| 6 | Miniature vLLM-style dispatcher | done (CPU) |

Ideas for later: a real piecewise capture (graphs around an eager attention call), `torch.compile(mode="reduce-overhead")` comparison, Nsight Systems traces of eager vs replay.

## References

- [vLLM: CUDA Graphs design](https://docs.vllm.ai/en/latest/design/cuda_graphs.html)
- [PyTorch: CUDA Graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
- [NVIDIA: Getting started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)

## License

MIT
