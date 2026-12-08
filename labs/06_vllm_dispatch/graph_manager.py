"""Lab 6: a miniature vLLM-style graph dispatcher.

Given a BatchDescriptor, decide how to run the step:

  FULL       replay one graph covering the whole forward pass, attention included
  PIECEWISE  replay graphs for everything *between* attention calls; run attention eagerly
  NONE       run the whole step eagerly (no compatible graph)

The rules below mirror the ideas in vLLM's CUDA Graphs design:
  - a full graph bakes in the attention layout, so it is only safe when the
    attention backend says it can handle that kind of batch
  - pure decode batches are described by request count, so they get dense,
    cheap-to-capture FULL graphs keyed by num_reqs
  - anything else is keyed by total tokens and usually runs PIECEWISE
  - anything bigger than the largest captured size falls back to eager

This is a teaching model. It is not vLLM's implementation and skips most of
its compatibility checks (LoRA, spec-decode details, cascade attention, ...).
"""
from __future__ import annotations

import bisect
import enum
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from batch_descriptor import BatchDescriptor


class RuntimeMode(enum.Enum):
    NONE = "eager"
    PIECEWISE = "piecewise"
    FULL = "full"


class AttnGraphSupport(enum.IntEnum):
    """What the attention backend can safely run inside a full graph (higher = more)."""
    NEVER = 0                         # attention must always run eagerly
    UNIFORM_SINGLE_TOKEN_DECODE = 1   # full graphs only for 1-token-per-request decode
    UNIFORM_BATCH = 2                 # full graphs for any uniform batch (e.g. spec decode)
    ALWAYS = 3                        # full graphs for mixed prefill/decode too


class Policy(enum.Enum):
    """Which graph types the server captures at startup."""
    NONE = "none"
    PIECEWISE = "piecewise"
    FULL_DECODE_ONLY = "full_decode_only"
    FULL_AND_PIECEWISE = "full_and_piecewise"


def capture_sizes(max_size: int) -> list[int]:
    """1, 2, 4, then every 8 up to 256, then every 16 (the vLLM-style default shape)."""
    sizes = [s for s in (1, 2, 4) if s <= max_size]
    sizes += list(range(8, min(max_size, 256) + 1, 8))
    sizes += list(range(272, max_size + 1, 16))
    return sizes


def smallest_fit(n: int, sizes: list[int]) -> int | None:
    i = bisect.bisect_left(sizes, n)
    return sizes[i] if i < len(sizes) else None


@dataclass
class Decision:
    mode: RuntimeMode
    key: BatchDescriptor | None        # padded descriptor used to look up the graph
    reason: str

    def __str__(self) -> str:
        if self.key is None:
            k = "-"
        elif self.key.uniform:
            k = f"{self.key.num_reqs} reqs x {self.key.query_len} tok"
        else:
            k = f"{self.key.num_tokens} tokens"   # token-keyed graphs ignore request count
        return f"{self.mode.name:<9} graph={k:<16} ({self.reason})"


@dataclass
class GraphManager:
    max_decode_reqs: int = 64
    max_num_tokens: int = 512
    policy: Policy = Policy.FULL_AND_PIECEWISE
    attn_support: AttnGraphSupport = AttnGraphSupport.UNIFORM_SINGLE_TOKEN_DECODE
    max_uniform_query_len: int = 4      # 1 + speculative tokens; longer "uniform" batches are prefills
    capture_fn: Callable[[RuntimeMode, BatchDescriptor], object] | None = None

    decode_sizes: list[int] = field(init=False)
    token_sizes: list[int] = field(init=False)
    cache: dict = field(init=False, default_factory=dict)
    stats: Counter = field(init=False, default_factory=Counter)

    def __post_init__(self):
        self.decode_sizes = capture_sizes(self.max_decode_reqs)
        self.token_sizes = capture_sizes(self.max_num_tokens)

    # ------------------------------------------------------------------ #
    def _is_uniform_decode(self, b: BatchDescriptor) -> bool:
        """Uniform AND short queries. A lone 37-token prefill is technically 'uniform' but isn't decode."""
        return b.uniform and b.query_len <= self.max_uniform_query_len

    def _full_allowed(self, b: BatchDescriptor) -> bool:
        if self.policy not in (Policy.FULL_DECODE_ONLY, Policy.FULL_AND_PIECEWISE):
            return False
        if b.is_pure_decode:
            return self.attn_support >= AttnGraphSupport.UNIFORM_SINGLE_TOKEN_DECODE
        if self._is_uniform_decode(b):
            return self.attn_support >= AttnGraphSupport.UNIFORM_BATCH
        return self.attn_support >= AttnGraphSupport.ALWAYS and self.policy != Policy.FULL_DECODE_ONLY

    def dispatch(self, b: BatchDescriptor) -> Decision:
        # 1. Uniform batches: key by request count, pad requests up to a decode bucket.
        uniform = self._is_uniform_decode(b)
        if uniform and self._full_allowed(b):
            reqs = smallest_fit(b.num_reqs, self.decode_sizes)
            if reqs is not None:
                key = BatchDescriptor(reqs * b.query_len, reqs, uniform=True)
                pad = f"{b.num_reqs} reqs padded to {reqs}" if reqs != b.num_reqs else "exact size"
                return Decision(RuntimeMode.FULL, key, f"uniform decode q={b.query_len}, {pad}")

        # 2. Mixed batch with a backend that can do anything: full graph keyed by tokens.
        if not uniform and self._full_allowed(b):
            tok = smallest_fit(b.num_tokens, self.token_sizes)
            if tok is not None:
                return Decision(RuntimeMode.FULL, BatchDescriptor(tok, 1),
                                f"backend supports mixed full graphs, tokens padded to {tok}")

        # 3. Piecewise: graphs around attention, keyed only by token count.
        if self.policy in (Policy.PIECEWISE, Policy.FULL_AND_PIECEWISE):
            tok = smallest_fit(b.num_tokens, self.token_sizes)
            if tok is not None:
                why = "not a uniform decode batch" if not uniform else "no full graph for this batch"
                return Decision(RuntimeMode.PIECEWISE, BatchDescriptor(tok, 1),
                                f"{why}, tokens padded to {tok}, attention eager")

        # 4. Nothing fits.
        if b.num_tokens > self.max_num_tokens:
            why = f"{b.num_tokens} tokens > largest captured size {self.max_num_tokens}"
        elif self.policy == Policy.NONE:
            why = "graphs disabled"
        else:
            why = "no compatible graph for this batch"
        return Decision(RuntimeMode.NONE, None, why)

    # ------------------------------------------------------------------ #
    def run(self, b: BatchDescriptor) -> Decision:
        """Dispatch, then look the graph up in the cache (capturing it on first use)."""
        d = self.dispatch(b)
        self.stats[d.mode] += 1
        if d.mode is RuntimeMode.NONE:
            return d
        cache_key = (d.mode, d.key)
        if cache_key not in self.cache:
            self.stats["captures"] += 1
            self.cache[cache_key] = self.capture_fn(d.mode, d.key) if self.capture_fn else "captured"
        else:
            self.stats["cache_hits"] += 1
        self.stats["padding_tokens"] += d.key.num_tokens - b.num_tokens
        self.stats["real_tokens"] += b.num_tokens
        return d
