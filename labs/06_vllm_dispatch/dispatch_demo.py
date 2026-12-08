"""Lab 6: feed batches to the miniature dispatcher and watch what it picks.

Runs on any machine (no GPU needed).

    python labs/06_vllm_dispatch/dispatch_demo.py
    python labs/06_vllm_dispatch/dispatch_demo.py --trace      # replay the Lab 5c scheduler trace
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.common import RESULTS_DIR, banner  # noqa: E402

from batch_descriptor import BatchDescriptor  # noqa: E402
from graph_manager import AttnGraphSupport, GraphManager, Policy, RuntimeMode  # noqa: E402


def walkthrough() -> None:
    banner("One batch, step by step")
    gm = GraphManager(max_decode_reqs=32)
    batch = BatchDescriptor(num_tokens=10, num_reqs=10, uniform=True)
    d = gm.dispatch(batch)
    print("Incoming batch:")
    print(f"  num_tokens = {batch.num_tokens}\n  num_reqs   = {batch.num_reqs}\n  uniform    = {batch.uniform}")
    print(f"\nAvailable decode graphs:\n  {gm.decode_sizes}")
    print(f"\nSelected graph:\n  {d.key.num_reqs} requests ({d.key.num_reqs - batch.num_reqs} padding rows)")
    print(f"\nExecution:\n  {'CUDA Graph replay (' + d.mode.value + ')' if d.mode is not RuntimeMode.NONE else 'eager'}")


def examples() -> None:
    banner("A range of batches (backend: full graphs for 1-token decode only)")
    gm = GraphManager(max_decode_reqs=64, max_num_tokens=512)
    cases = [
        ("10 decodes", [1] * 10),
        ("1 decode", [1]),
        ("64 decodes", [1] * 64),
        ("65 decodes (above max decode graph)", [1] * 65),
        ("8 reqs x 4 tokens (spec decode)", [4] * 8),
        ("3 decodes + 1 prefill chunk of 200", [1, 1, 1, 200]),
        ("1 prefill of 37 tokens", [37]),
        ("prefill of 2,000 tokens", [2000]),
    ]
    for name, tokens in cases:
        b = BatchDescriptor.from_tokens_per_req(tokens)
        print(f"{name:<38} {str(b):<30} -> {gm.dispatch(b)}")


def backend_comparison() -> None:
    banner("Same batches, different attention backends")
    batches = {
        "16 decodes": BatchDescriptor.from_tokens_per_req([1] * 16),
        "8 x 4 spec": BatchDescriptor.from_tokens_per_req([4] * 8),
        "mixed 3+200": BatchDescriptor.from_tokens_per_req([1, 1, 1, 200]),
    }
    print(f"{'attention backend can do':<30}" + "".join(f"{k:>14}" for k in batches))
    for support in AttnGraphSupport:
        gm = GraphManager(attn_support=support)
        row = "".join(f"{gm.dispatch(b).mode.name:>14}" for b in batches.values())
        print(f"{support.name:<30}{row}")
    print("\nThe more the attention kernel tolerates inside a captured graph, the more")
    print("batches get a FULL graph. That's why vLLM asks each backend what it supports.")


def policy_comparison() -> None:
    banner("Same batches, different startup policies")
    b_dec = BatchDescriptor.from_tokens_per_req([1] * 16)
    b_mix = BatchDescriptor.from_tokens_per_req([1, 1, 1, 200])
    for policy in Policy:
        gm = GraphManager(policy=policy)
        print(f"{policy.value:<20} decode -> {gm.dispatch(b_dec).mode.name:<9}  "
              f"mixed -> {gm.dispatch(b_mix).mode.name}")


def replay_trace(path: Path) -> None:
    banner(f"Replaying scheduler trace: {path.name}")
    if not path.exists():
        print(f"{path} not found. Generate it first:\n  python labs/05_llm_workload/mixed_batch.py")
        return
    gm = GraphManager(max_decode_reqs=64, max_num_tokens=512)   # 512 = vLLM's usual max capture size
    with path.open() as f:
        for row in csv.DictReader(f):
            uniform = row["uniform_decode"] == "1"
            n_tok, n_req = int(row["num_tokens"]), int(row["num_reqs"])
            gm.run(BatchDescriptor(n_tok, n_req, uniform=uniform and n_tok % n_req == 0))
    s = gm.stats
    total = s[RuntimeMode.FULL] + s[RuntimeMode.PIECEWISE] + s[RuntimeMode.NONE]
    for m in RuntimeMode:
        print(f"  {m.name:<10} {s[m]:>6} steps ({100 * s[m] / total:5.1f}%)")
    print(f"  graphs captured  {s['captures']:>6}   cache hits {s['cache_hits']:,}")
    pad = s["padding_tokens"] / max(1, s["real_tokens"] + s["padding_tokens"])
    print(f"  padding overhead {100 * pad:5.1f}% of tokens computed in graph steps")
    if s[RuntimeMode.NONE]:
        print(f"\nEager steps are the ones with more than {gm.max_num_tokens} tokens (big prefill chunks).")
        print("Raising the max capture size covers them, at the cost of startup time and graph memory.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", nargs="?", const=str(RESULTS_DIR / "batch_trace.csv"),
                   help="replay a scheduler trace CSV (default: Lab 5c output)")
    args = p.parse_args()

    walkthrough()
    examples()
    backend_comparison()
    policy_comparison()
    if args.trace:
        replay_trace(Path(args.trace))
    print("\nCompare with the real thing: docs/05-how-vllm-uses-cuda-graphs.md")


if __name__ == "__main__":
    main()
