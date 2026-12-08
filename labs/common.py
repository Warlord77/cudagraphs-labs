"""Shared helpers for every lab: device checks, timing, stats and CSV output.

Run labs from the repository root, for example:

    python labs/03_cuda_graphs/graph_replay.py
"""
from __future__ import annotations

import csv
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #

def import_torch():
    """Import torch with a readable error instead of a stack trace."""
    try:
        import torch  # noqa: F401
    except ImportError:
        sys.exit("PyTorch is not installed. Run: pip install -r requirements.txt")
    return torch


def has_cuda() -> bool:
    torch = import_torch()
    return torch.cuda.is_available()


def require_cuda(lab_name: str) -> None:
    """Exit with an explanation when a lab needs an NVIDIA GPU and none is present."""
    if has_cuda():
        return
    print(
        f"\n[{lab_name}] needs an NVIDIA GPU with a CUDA build of PyTorch.\n"
        f"  This machine: {platform.system()} {platform.machine()}, CUDA available = False\n\n"
        "  CUDA Graphs are an NVIDIA CUDA feature. Apple Silicon (MPS) and CPU builds\n"
        "  cannot capture or replay them. Options:\n"
        "    - a cloud GPU (any recent NVIDIA card is fine for these labs)\n"
        "    - an NVIDIA Linux workstation\n\n"
        "  CPU-friendly parts you can still run here:\n"
        "    python labs/01_gpu_basics/tensor_operations.py\n"
        "    python labs/05_llm_workload/mixed_batch.py --cpu-only\n"
        "    python labs/06_vllm_dispatch/dispatch_demo.py\n"
    )
    sys.exit(0)


def describe_environment() -> dict:
    torch = import_torch()
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "platform": f"{platform.system()} {platform.machine()}",
    }
    return env


def print_environment() -> dict:
    env = describe_environment()
    print("Environment")
    for k, v in env.items():
        print(f"  {k:<15} {v}")
    print()
    return env


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #

@dataclass
class Stats:
    median_us: float
    p90_us: float
    p99_us: float
    mean_us: float
    n: int

    def row(self) -> dict:
        return {
            "median_us": round(self.median_us, 2),
            "p90_us": round(self.p90_us, 2),
            "p99_us": round(self.p99_us, 2),
            "mean_us": round(self.mean_us, 2),
            "samples": self.n,
        }

    def __str__(self) -> str:
        return f"median {self.median_us:9.1f} us   p90 {self.p90_us:9.1f} us   p99 {self.p99_us:9.1f} us"


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(q / 100 * (len(s) - 1)))))
    return s[k]


def summarize(samples_us: list[float]) -> Stats:
    return Stats(
        median_us=statistics.median(samples_us),
        p90_us=percentile(samples_us, 90),
        p99_us=percentile(samples_us, 99),
        mean_us=statistics.fmean(samples_us),
        n=len(samples_us),
    )


def time_cuda(fn: Callable[[], object], iters: int = 200, warmup: int = 20) -> Stats:
    """Time fn() on the GPU with CUDA events, one sample per call.

    Each sample covers CPU submission plus GPU execution of one call, because we
    record the start event, call fn (which enqueues work), record the end event
    and synchronize. That is exactly the cost CUDA Graphs attack.
    """
    torch = import_torch()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)  # ms -> us
    return summarize(samples)


def time_wall(fn: Callable[[], object], iters: int = 200, warmup: int = 20,
              sync: Callable[[], None] | None = None) -> Stats:
    """Wall-clock timing, for CPU code or when you want end-to-end host time."""
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        samples.append((time.perf_counter() - t0) * 1e6)
    return summarize(samples)


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def write_csv(name: str, rows: Iterable[dict], env: dict | None = None) -> Path:
    """Write rows to benchmarks/results/<name>.csv, tagging each with the GPU and versions."""
    rows = list(rows)
    if not rows:
        return RESULTS_DIR / f"{name}.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    env = env or describe_environment()
    tagged = [{**r, "gpu": env["gpu"], "torch": env["torch"], "cuda": env["cuda_runtime"]} for r in rows]
    path = RESULTS_DIR / f"{name}.csv"
    with path.open("w", newline="") as f:
        # Labs may mix row types (e.g. Lab 4b), so use the union of all columns.
        fields = list(dict.fromkeys(k for r in tagged for k in r))
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(tagged)
    try:
        shown = path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        shown = path
    print(f"\nWrote {shown}")
    return path


def banner(title: str) -> None:
    line = "=" * len(title)
    print(f"\n{line}\n{title}\n{line}")


def env_flag(name: str, default: int) -> int:
    """Read an integer override from the environment (handy for quick runs: ITERS=50)."""
    return int(os.environ.get(name, default))
