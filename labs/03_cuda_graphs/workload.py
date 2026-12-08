"""The workload every Lab 3 script shares.

A chain of small elementwise ops (add, mul, relu, ...) on one tensor. It is
deliberately boring: the point is the *number of launches*, not the math.

Capture-safety rules this workload follows (and your own code must follow):
  - reads its input from a pre-allocated static buffer, never a new tensor
  - no .item(), print(), .cpu() or Python branching on GPU values
  - no CPU-side randomness or allocation that changes between calls
"""
from __future__ import annotations

import torch

SIZES = {
    "small": 1 << 10,      # 1K elements: pure launch overhead
    "medium": 1 << 18,     # 256K elements: launch and compute about equal on many GPUs
    "large": 1 << 24,      # 16M elements: memory bandwidth dominates
}


def make_inputs(num_elements: int, device: str = "cuda") -> dict[str, torch.Tensor]:
    """Static buffers. Graph replay reads from exactly these addresses every time."""
    return {
        "x": torch.randn(num_elements, device=device),
        "y": torch.randn(num_elements, device=device),
    }


def workload(buf: dict[str, torch.Tensor], num_ops: int = 30) -> torch.Tensor:
    """num_ops elementwise kernels in a row. Each loop iteration launches ~3 kernels."""
    x, y = buf["x"], buf["y"]
    a = x
    for _ in range(num_ops // 3):
        a = a + y            # kernel 1
        a = a * 0.5          # kernel 2
        a = torch.relu(a)    # kernel 3
    return a
