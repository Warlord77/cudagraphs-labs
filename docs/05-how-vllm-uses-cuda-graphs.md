# 05 · How vLLM uses CUDA Graphs

> Lab: `python labs/06_vllm_dispatch/dispatch_demo.py --trace`

This page connects Lab 6's toy dispatcher to the real design. vLLM's internals change between releases, so treat the names here as a map and check the current [vLLM CUDA Graphs design doc](https://docs.vllm.ai/en/latest/design/cuda_graphs.html) and source before relying on details.

## The moving parts

| vLLM concept | What it does | In this repo |
|---|---|---|
| **Runtime modes** (`NONE`, `PIECEWISE`, `FULL`) | How a given step executes: eagerly, with graphs around attention, or with one graph for the whole forward pass | `RuntimeMode` in `graph_manager.py` |
| **Startup policy** (e.g. `FULL_AND_PIECEWISE`, `FULL_DECODE_ONLY`, `PIECEWISE`) | Which graph types get captured when the server starts | `Policy` |
| **Batch descriptor** | Small immutable key describing a step (token count, whether it's a uniform decode batch, …), used to look graphs up | `BatchDescriptor` in `batch_descriptor.py` |
| **Dispatcher** | Given a step, picks the runtime mode and the padded descriptor to replay | `GraphManager.dispatch()` |
| **Graph wrapper** | Wraps a runnable (a piece of the model, or all of it), captures on first use per descriptor, replays afterwards | `GraphManager.run()` + `cache` (simulated) |
| **Attention backend capability** | Each attention backend declares what it can safely run inside a full graph | `AttnGraphSupport` |
| **Capture sizes** | The bucket list: 1, 2, 4, then steps of 8, then steps of 16 above 256 (defaults vary by version and config) | `capture_sizes()` |

## The decision, in plain words

1. **Is this a uniform decode batch?** (every request has the same small number of query tokens: 1 for plain decode, 1 + k with speculative decoding)
   If the attention backend supports full graphs for it, pad the request count up to a decode bucket and replay a **full graph**.
2. **Otherwise, does the token count fit a captured size?**
   Pad tokens up to the nearest size and replay **piecewise graphs**: everything between attention calls is replayed, and attention runs eagerly with the real layout.
   (If the backend can run *any* batch inside a full graph, a mixed batch can get a full graph here instead.)
3. **Otherwise** (more tokens than the largest captured size, or graphs disabled), run **eagerly**.

`dispatch_demo.py` prints this decision for a range of batches, across attention-backend capabilities and startup policies, and replays the Lab 5c scheduler trace through it.

## What the toy leaves out

This lab simulates the selection idea. It doesn't reproduce vLLM's implementation. Things the real system handles that this repo doesn't:

- `torch.compile` integration and how the model is split at attention boundaries for piecewise capture
- LoRA, multimodal inputs, cascade attention and other features that change graph compatibility
- data/tensor parallel coordination (all ranks must agree on the padded shape)
- memory profiling of graph pools before the KV cache is sized
- the exact padding rules and size lists of any particular release

## Further reading

- [vLLM: CUDA Graphs design](https://docs.vllm.ai/en/latest/design/cuda_graphs.html)
- [PyTorch: CUDA Graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
- [NVIDIA: Getting started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)
- inferlite (`serve.py`): a single-file engine that captures decode graphs at 1, 2, 4 and every 8, largest first into one pool
