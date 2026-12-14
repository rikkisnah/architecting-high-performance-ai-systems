# #ai-assisted with Claude (Anthropic) with human supervision
"""Compare eager launches with CUDA Graph replay: a helpful and a useless case.

Run: python cuda_graph_demo.py
"""
import time

import torch


def many_small_kernels(x, steps=50):
    for _ in range(steps):
        x = torch.relu(x * 1.01 + 0.1)  # 3 tiny kernels per step
    return x


def one_big_matmul(x):
    return x @ x


def ms_per_iter(fn, iters):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3 / iters


def capture(workload, static_x):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm-up on a side stream, as the docs require
        for _ in range(3):
            workload(static_x)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        workload(static_x)
    return graph


def compare(name, workload, static_x, iters):
    eager = ms_per_iter(lambda: workload(static_x), iters)
    graph = capture(workload, static_x)
    replay = ms_per_iter(graph.replay, iters)
    print(f"{name:<22} eager {eager:8.3f} ms  graph {replay:8.3f} ms  speedup {eager / replay:5.2f}x")


def main():
    torch.manual_seed(0)
    small = torch.randn(1024, device="cuda")
    big = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    compare("150 small kernels", many_small_kernels, small, iters=200)
    compare("one 4096^2 fp16 matmul", one_big_matmul, big, iters=3)


if __name__ == "__main__":
    main()
