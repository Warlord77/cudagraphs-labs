"""Lab 5c: mixed batches. Why decode and prefill need different graph strategies.

Pure CPU simulation of a continuous-batching scheduler (like inferlite's or
vLLM's): requests arrive, running requests decode one token per step, and
new prompts are prefilled in chunks under a shared token budget.

For every step we record (num_tokens, num_reqs, uniform_decode) and ask:
  - how many distinct shapes show up?
  - how many steps are pure decode (one token per request)?
  - what fraction of steps could a small set of graphs cover?

It also writes the trace to benchmarks/results/batch_trace.csv, which the
Lab 6 dispatcher can replay:  python labs/06_vllm_dispatch/dispatch_demo.py --trace

    python labs/05_llm_workload/mixed_batch.py
"""
from __future__ import annotations

import argparse
import collections
import csv
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_dynamic_shapes"))
from labs.common import RESULTS_DIR, banner  # noqa: E402

from graph_buckets import make_capture_sizes, pick_bucket  # noqa: E402


@dataclass
class Req:
    rid: int
    prompt_len: int
    max_new: int
    prefilled: int = 0
    generated: int = 0

    @property
    def in_prefill(self) -> bool:
        return self.prefilled < self.prompt_len


@dataclass
class Step:
    num_tokens: int
    num_reqs: int
    uniform_decode: bool
    tokens_per_req: list[int] = field(default_factory=list)


def simulate(steps: int, arrival_rate: float, token_budget: int, max_seqs: int,
             seed: int = 0) -> list[Step]:
    rng = random.Random(seed)
    waiting: collections.deque[Req] = collections.deque()
    running: list[Req] = []
    trace, rid = [], 0

    for _ in range(steps):
        # Poisson-ish arrivals with a long-tailed prompt length.
        for _ in range(sum(rng.random() < arrival_rate / 4 for _ in range(4))):
            prompt = int(min(8000, rng.lognormvariate(5.5, 1.0)))   # median ~245 tokens
            waiting.append(Req(rid, max(1, prompt), rng.randint(16, 512)))
            rid += 1

        budget, sched = token_budget, []
        for r in running:                                   # running requests first
            want = (r.prompt_len - r.prefilled) if r.in_prefill else 1
            take = min(want, budget)
            if take == 0:
                continue
            sched.append((r, take))
            budget -= take
        while waiting and budget > 0 and len(running) < max_seqs:   # then admit new ones
            r = waiting.popleft()
            take = min(r.prompt_len, budget)
            running.append(r)
            sched.append((r, take))
            budget -= take

        if not sched:
            continue
        per_req = [t for _, t in sched]
        trace.append(Step(sum(per_req), len(per_req), all(t == 1 for t in per_req), per_req))

        for r, t in sched:                                  # advance state
            if r.in_prefill:
                r.prefilled += t
                if not r.in_prefill:
                    r.generated += 1                        # prompt done -> first token sampled
            else:
                r.generated += 1
        running = [r for r in running if r.generated < r.max_new]
    return trace


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--arrival-rate", type=float, default=0.3, help="avg new requests per step")
    p.add_argument("--token-budget", type=int, default=2048)
    p.add_argument("--max-seqs", type=int, default=64)
    p.add_argument("--cpu-only", action="store_true", help="accepted for symmetry; this lab is CPU-only")
    args = p.parse_args()

    trace = simulate(args.steps, args.arrival_rate, args.token_budget, args.max_seqs)
    decode = [s for s in trace if s.uniform_decode]
    mixed = [s for s in trace if not s.uniform_decode]

    banner("Scheduler trace summary")
    print(f"steps simulated          {len(trace):,}")
    print(f"pure decode steps        {len(decode):,} ({100 * len(decode) / len(trace):.1f}%)")
    print(f"steps with prefill       {len(mixed):,} ({100 * len(mixed) / len(trace):.1f}%)")

    banner("How many distinct shapes?")
    d_shapes = {s.num_reqs for s in decode}
    m_shapes = {(s.num_tokens, tuple(s.tokens_per_req)) for s in mixed}
    m_tokens = {s.num_tokens for s in mixed}
    print(f"decode steps : {len(d_shapes):>5} distinct shapes  (described fully by batch size)")
    print(f"mixed steps  : {len(m_tokens):>5} distinct token counts, "
          f"{len(m_shapes):,} distinct per-request layouts")

    decode_sizes = make_capture_sizes(args.max_seqs)
    token_sizes = make_capture_sizes(args.token_budget)
    banner("Coverage with a fixed set of graphs")
    print(f"decode graphs ({len(decode_sizes)}): {decode_sizes}")
    hit = sum(pick_bucket(s.num_reqs, decode_sizes) is not None for s in decode)
    print(f"  pure-decode steps covered by a full graph: {hit}/{len(decode)} "
          f"({100 * hit / max(1, len(decode)):.0f}%)")
    hit_m = sum(pick_bucket(s.num_tokens, token_sizes) is not None for s in mixed)
    print(f"token-count graphs: {len(token_sizes)} sizes up to {args.token_budget}")
    print(f"  mixed steps whose token count fits a bucket: {hit_m}/{len(mixed)}")
    print("  ...but a full graph for a mixed step would also bake in each request's")
    print("  attention layout, and those almost never repeat. That's why vLLM uses")
    print("  piecewise graphs (capture everything except attention) for mixed steps,")
    print("  and full graphs only where the attention backend can handle it.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "batch_trace.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "num_tokens", "num_reqs", "uniform_decode"])
        for i, s in enumerate(trace):
            w.writerow([i, s.num_tokens, s.num_reqs, int(s.uniform_decode)])
    print(f"\nWrote {out.relative_to(RESULTS_DIR.parents[1])} ({len(trace)} steps)")
    print("Next: python labs/06_vllm_dispatch/dispatch_demo.py --trace")


if __name__ == "__main__":
    main()
