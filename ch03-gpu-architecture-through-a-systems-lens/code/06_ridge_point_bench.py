# Chapter 3, GPU Architecture Through a Systems Lens
# Section: Extracting performance from a GPU > Watching the ridge point move
# Listing 1 of 2: create the weight matrix once and define the timing function bench().
# Runs alone but prints nothing, because it only defines W and bench(). The second listing,
# 07_ridge_point_report.py, uses both. To run the pair as one program:
#   cat 06_ridge_point_bench.py 07_ridge_point_report.py | python -
# Needs PyTorch with CUDA support and an NVIDIA GPU.
# The code below this header is exactly as printed in the chapter.

import torch, time

H = 8192
W = torch.randn(H, H, device="cuda", dtype=torch.bfloat16)

def bench(T, iters=20):
    X = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):            # warm up and let PyTorch pick kernels
        Y = X @ W
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        Y = X @ W
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters
