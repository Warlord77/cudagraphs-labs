"""Lab 6: the key a graph is looked up by.

vLLM describes each step with a small immutable descriptor and uses it as a
dictionary key into its captured graphs. This is a simplified version of
that idea, not vLLM's actual class (its fields change between releases).
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class BatchDescriptor:
    num_tokens: int          # total tokens in the step (all requests packed together)
    num_reqs: int            # requests in the step
    uniform: bool = False    # every request has the same number of query tokens

    def __post_init__(self):
        if self.num_tokens < self.num_reqs or self.num_reqs < 1:
            raise ValueError(f"need num_tokens >= num_reqs >= 1, got {self}")
        if self.uniform and self.num_tokens % self.num_reqs:
            raise ValueError(f"uniform batch must have equal tokens per request, got {self}")

    @property
    def query_len(self) -> int | None:
        """Tokens per request for a uniform batch (1 = plain decode, >1 = e.g. speculative decode)."""
        return self.num_tokens // self.num_reqs if self.uniform else None

    @property
    def is_pure_decode(self) -> bool:
        return self.uniform and self.query_len == 1

    @classmethod
    def from_tokens_per_req(cls, tokens_per_req: list[int]) -> "BatchDescriptor":
        """Build from what the scheduler produced, e.g. [1, 1, 1, 512] for 3 decodes + 1 prefill."""
        return cls(num_tokens=sum(tokens_per_req), num_reqs=len(tokens_per_req),
                   uniform=len(set(tokens_per_req)) == 1)

    def padded_to(self, num_tokens: int, num_reqs: int | None = None) -> "BatchDescriptor":
        return replace(self, num_tokens=num_tokens, num_reqs=num_reqs or self.num_reqs)

    def __str__(self) -> str:
        kind = f"uniform q={self.query_len}" if self.uniform else "mixed"
        return f"<tokens={self.num_tokens} reqs={self.num_reqs} {kind}>"
