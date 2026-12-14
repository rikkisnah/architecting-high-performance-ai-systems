# #ai-assisted with Claude (Anthropic) with human supervision
"""Spot compile-does-not-help cases: profile kernels, compute achieved GB/s vs peak.

Run:  python slow_kernel_demo.py
A kernel is "fine" if memory-bound and near peak GB/s; a tiny op is launch-bound,
so GB/s is meaningless and compiled (guards + wrapper) can be slower than eager.
"""
import os
import time

# One compile thread: Inductor's worker pool fails in some sandboxes.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch  # noqa: E402
from torch.autograd import DeviceType  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

RUNS = 20


def peak_bandwidth_gbs():
    """DDR transfers twice per memory clock: GB/s = 2 * clock(Hz) * bus_bytes."""
    p = torch.cuda.get_device_properties(0)
    return 2 * p.memory_clock_rate * 1e3 * (p.memory_bus_width / 8) / 1e9


def kernel_table(fn, x):
    """Profile RUNS calls; return [(kernel_name, mean_us)] for CUDA kernels."""
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(RUNS):
            fn(x)
        torch.cuda.synchronize()
    return [(e.key, e.self_device_time_total / e.count)
            for e in prof.key_averages()
            if e.device_type == DeviceType.CUDA and not e.key.startswith("Memset")]


def wall_us_per_call(fn, x, calls=200):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        fn(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / calls * 1e6


def report_kernels(label, fn, x, bytes_moved):
    peak = peak_bandwidth_gbs()
    for mode, impl in (("eager", fn), ("compiled", torch.compile(fn))):
        impl(x)  # compile / warm up
        print(f"[{label}] {mode}: {wall_us_per_call(impl, x):.1f} us per call end to end")
        for name, us in sorted(kernel_table(impl, x), key=lambda t: -t[1]):
            gbs = bytes_moved / (us * 1e-6) / 1e9
            print(f"   {name.replace("void ", "").split("<")[0][-44:]:<44} {us:8.1f} us  {gbs:6.1f} GB/s  {100 * gbs / peak:5.1f}% of peak")


def main():
    print(f"GPU peak memory bandwidth: {peak_bandwidth_gbs():.0f} GB/s (from device properties)")
    tiny = torch.randn(256, device="cuda")
    report_kernels("tiny: relu(x+1)*2, 256 floats", lambda t: torch.relu(t + 1) * 2, tiny, 256 * 4 * 2)
    big = torch.randn(4096, 4096, device="cuda")
    report_kernels("transposed add: x.t()+1, 4096^2", lambda t: t.t() + 1, big, 4096 * 4096 * 4 * 2)
    wide = torch.randn(8192, 4096, device="cuda")
    report_kernels("column sum: x.sum(0), 8192x4096", lambda t: t.sum(0), wide, 8192 * 4096 * 4)


if __name__ == "__main__":
    main()
