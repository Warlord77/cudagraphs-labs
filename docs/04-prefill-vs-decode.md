# 04 · Dynamic shapes, prefill and decode

> Labs: `labs/04_dynamic_shapes/*`, `labs/05_llm_workload/*`

## One graph, one shape

A graph captured at batch 8 can't run batch 13: its kernels were launched with grid sizes for 8 rows and read from buffers sized for 8 rows. You have three choices:

1. Run eagerly whenever the shape doesn't match.
2. Capture a graph for every shape you might see. (Capture time and memory explode.)
3. **Capture a few sizes ("buckets") and pad up to the nearest one.**

Option 3 is what inference engines do. A common bucket list is `1, 2, 4, 8, 16, 24, 32, …`: dense at the small end, where padding 3 → 8 would waste most of the step, and every 8 after that. Lab 4b compares padding waste for powers of two, this list, and every size.

Capturing many buckets costs memory. Capturing them **largest first into one shared memory pool** lets the smaller graphs reuse the biggest graph's workspace, so total memory is close to the largest graph alone. Lab 4b plots shared vs separate pools.

## Prefill and decode have very different shapes

| | Prefill | Decode |
|---|---|---|
| Tokens per request | the whole prompt (1 to thousands) | exactly 1 |
| Step shape described by | every request's prompt length | just the batch size |
| Bottleneck | compute (lots of math per weight read) | memory bandwidth and, at small batch, **CPU launches** |
| CUDA Graph benefit | small, and shrinks as prompts grow | large |
| Number of distinct shapes | effectively unbounded | bounded by max batch size |

Decode is the shape CUDA Graphs were made for: one number describes the step, and every step looks like every other step at that batch size. Lab 5b captures one graph per decode bucket and measures the gain. Lab 5a shows the gain shrinking for prefill as the prompt grows.

## Mixed batches

With continuous batching and chunked prefill, many steps contain both decodes and a chunk of someone's prompt. Lab 5c simulates a scheduler and counts shapes: pure-decode steps collapse to a few dozen shapes; mixed steps produce hundreds of distinct per-request layouts.

The token *count* of a mixed step can be bucketed. The attention *layout* (which tokens belong to which request, what each can see) can't, because it changes every step. That's why vLLM splits the model into pieces:

- **piecewise graphs** capture everything *between* attention calls (projections, MLPs, norms), keyed by token count
- **attention runs eagerly** in between, with whatever layout the step needs
- **full graphs**, attention included, are used only for batches the attention backend can handle inside a graph (typically uniform decode)

Lab 6 builds a toy version of exactly that decision.

## Padding safely

Padding rows are computed for nothing, which is fine. They must also be **harmless**:

- In an MLP, rows are independent, so padding can't leak into real rows.
- In attention with a KV cache, padded tokens must not write over real cache entries or be attended to. vLLM and inferlite point padded slots at a reserved null block. This repo's toy model gives padded rows a sequence length of 0 in batch slots no real request uses.
