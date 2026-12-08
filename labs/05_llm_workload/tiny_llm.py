"""A toy decoder-only transformer, just big enough to behave like an LLM step.

Random weights, no tokenizer. What matters is the *shape* of the work:
  - prefill: many tokens of one request, causal attention over themselves
  - decode : one token per request, attention over that request's KV cache

The decode path is written to be capture-safe:
  - the KV cache is one pre-allocated tensor per layer
  - the write position comes from a GPU tensor (seq_lens), not a Python int
  - the attention mask is built on the GPU from seq_lens, so no host sync
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Config:
    hidden: int = 512
    heads: int = 8
    layers: int = 8
    max_batch: int = 64
    max_len: int = 512

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads


class Layer(torch.nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.norm1 = torch.nn.LayerNorm(cfg.hidden)
        self.qkv = torch.nn.Linear(cfg.hidden, 3 * cfg.hidden, bias=False)
        self.out = torch.nn.Linear(cfg.hidden, cfg.hidden, bias=False)
        self.norm2 = torch.nn.LayerNorm(cfg.hidden)
        self.up = torch.nn.Linear(cfg.hidden, 4 * cfg.hidden, bias=False)
        self.down = torch.nn.Linear(4 * cfg.hidden, cfg.hidden, bias=False)

    def _split(self, t: torch.Tensor, b: int, s: int) -> torch.Tensor:
        return t.view(b, s, self.cfg.heads, self.cfg.head_dim).transpose(1, 2)   # [B, H, S, D]

    def prefill(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, S, hidden]. Causal self-attention over the prompt."""
        b, s, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = (self._split(t, b, s) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, s, -1))
        return x + self.down(F.gelu(self.up(self.norm2(x))))

    def decode(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
               seq_lens: torch.Tensor) -> torch.Tensor:
        """x: [B, hidden], one new token per request.
        k_cache/v_cache: [B, H, max_len, D] (views of the full cache).
        seq_lens: [B] int64 on GPU, tokens already in each request's cache.
        """
        b = x.shape[0]
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = (t.view(b, self.cfg.heads, self.cfg.head_dim) for t in (q, k, v))

        rows = torch.arange(b, device=x.device)
        k_cache[rows, :, seq_lens] = k            # write new K/V at position seq_lens
        v_cache[rows, :, seq_lens] = v

        positions = torch.arange(self.cfg.max_len, device=x.device)
        mask = (positions[None, :] <= seq_lens[:, None])[:, None, None, :]   # [B,1,1,L]
        a = F.scaled_dot_product_attention(q[:, :, None, :], k_cache, v_cache, attn_mask=mask)
        x = x + self.out(a.reshape(b, -1))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class TinyLLM(torch.nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.layers = torch.nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))

    def allocate_kv_cache(self, device="cuda", dtype=torch.float32):
        shape = (self.cfg.max_batch, self.cfg.heads, self.cfg.max_len, self.cfg.head_dim)
        self.k_cache = [torch.zeros(shape, device=device, dtype=dtype) for _ in self.layers]
        self.v_cache = [torch.zeros(shape, device=device, dtype=dtype) for _ in self.layers]

    @torch.no_grad()
    def prefill(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer.prefill(x)
        return x

    @torch.no_grad()
    def decode(self, x: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        for i, layer in enumerate(self.layers):
            x = layer.decode(x, self.k_cache[i][:b], self.v_cache[i][:b], seq_lens)
        return x


def build(cfg: Config | None = None, device: str = "cuda") -> TinyLLM:
    torch.manual_seed(0)
    cfg = cfg or Config()
    model = TinyLLM(cfg).to(device).eval()
    model.allocate_kv_cache(device)
    return model
