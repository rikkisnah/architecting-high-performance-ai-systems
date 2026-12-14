# #ai-assisted with Claude (Anthropic) with human supervision
"""Show why time.time() alone measures the kernel launch, not the kernel.

Run: python cpu_gpu_timing.py
"""
import time

import torch


def matmul_chain(x, w, steps=3):
    for _ in range(steps):
        x = torch.matmul(x, w)
    return x


def time_without_sync(x, w):
    start = time.time()
    matmul_chain(x, w)  # returns as soon as the launches are queued
    elapsed = time.time() - start
    torch.cuda.synchronize()  # drain the queue before the next measurement
    return elapsed * 1e3


def time_with_sync(x, w):
    torch.cuda.synchronize()
    start = time.time()
    matmul_chain(x, w)
    torch.cuda.synchronize()
    return (time.time() - start) * 1e3


def time_with_events(x, w):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    matmul_chain(x, w)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)


def main():
    torch.manual_seed(0)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * 0.01
    w = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * 0.01
    matmul_chain(x, w)  # warm-up: cuBLAS handle, kernel load
    torch.cuda.synchronize()
    print(f"time.time(), no sync   : {time_without_sync(x, w):8.3f} ms  (enqueue only)")
    print(f"time.time(), with sync : {time_with_sync(x, w):8.3f} ms")
    print(f"CUDA events            : {time_with_events(x, w):8.3f} ms")


if __name__ == "__main__":
    main()
