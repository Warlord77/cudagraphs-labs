"""Lab 1: how the CPU and GPU actually cooperate.

What you'll see:
  1. A GPU op returns to Python *before* the GPU has finished it (asynchronous launch).
  2. torch.cuda.synchronize() is where the CPU waits for the GPU to catch up.
  3. Work on one stream runs in order. Separate streams can overlap.
  4. Reading a GPU value from Python (.item(), print, .cpu()) forces a hidden sync.

Runs on CPU too (it explains what would differ), but the timings only mean
something on an NVIDIA GPU.

    python labs/01_gpu_basics/tensor_operations.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from labs.common import banner, import_torch, print_environment  # noqa: E402

torch = import_torch()


def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def cpu_walkthrough() -> None:
    banner("No CUDA device: CPU walkthrough")
    x = torch.randn(2048, 2048)
    t0 = time.perf_counter()
    y = x @ x
    print(f"CPU matmul 2048x2048 returned after {ms(t0):.1f} ms.")
    print("On a CPU, the call returns only when the math is done (synchronous).")
    print("On a GPU, the same call returns in microseconds: Python just *enqueues* a kernel.")
    print("Run this lab on an NVIDIA machine to see that difference measured.\n")
    del y


def async_launch() -> None:
    banner("1. Kernel launches are asynchronous")
    x = torch.randn(8192, 8192, device="cuda")
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    y = x @ x                     # enqueue one big matmul kernel
    launch_ms = ms(t0)
    torch.cuda.synchronize()      # now wait for it
    total_ms = ms(t0)

    print(f"Python got control back after  {launch_ms:8.3f} ms  (just the launch)")
    print(f"The GPU actually finished after {total_ms:8.3f} ms  (launch + execution)")
    print("The gap is the GPU still working while the CPU is free to queue more work.")
    del y


def hidden_sync() -> None:
    banner("2. Reading a value from the GPU forces a sync")
    x = torch.randn(8192, 8192, device="cuda")
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    s = (x @ x).sum()             # still async
    queued = ms(t0)
    value = s.item()              # .item() must wait for the result
    waited = ms(t0)
    print(f"queued matmul+sum in {queued:.3f} ms, .item() returned after {waited:.3f} ms (value {value:.1f})")
    print("print(t), t.cpu(), t.tolist(), `if t > 0:` all do the same hidden wait.")
    print("Inside a captured CUDA Graph, a sync like this is illegal: capture fails.")


def kernel_count() -> None:
    banner("3. Every PyTorch op is (at least) one kernel launch")
    x = torch.randn(256, device="cuda")
    y = torch.randn(256, device="cuda")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        a = x + y
        b = a * 2
        c = torch.relu(b)
        torch.cuda.synchronize()
    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    print(f"3 Python lines -> {len(kernels)} CUDA kernels:")
    for e in kernels:
        print(f"   {e.name[:70]}")
    print("Each of those is a separate launch the CPU has to submit. Lab 2 measures that cost.")
    del c


def streams() -> None:
    banner("4. Streams: ordered queues of GPU work")
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()

    def run(n_streams: int) -> float:
        ss = [torch.cuda.Stream() for _ in range(n_streams)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(8):
            with torch.cuda.stream(ss[i % n_streams]):
                (a if i % 2 else b) @ a
        torch.cuda.synchronize()
        return ms(t0)

    run(1); run(2)  # warm up
    one, two = run(1), run(2)
    print(f"8 matmuls on 1 stream : {one:7.2f} ms")
    print(f"8 matmuls on 2 streams: {two:7.2f} ms")
    print("Big matmuls already fill the GPU, so two streams rarely help here. Streams")
    print("matter when kernels are small and leave most of the GPU idle.")
    print("CUDA Graph capture also happens on a (non-default) stream; you'll see why in Lab 3.")


def main() -> None:
    print_environment()
    if not torch.cuda.is_available():
        cpu_walkthrough()
        return
    async_launch()
    hidden_sync()
    kernel_count()
    streams()
    print("\nNext: python labs/02_launch_overhead/benchmark_launch_overhead.py")


if __name__ == "__main__":
    main()
