# #ai-assisted with Claude (Anthropic) with human supervision
"""Force each scaled_dot_product_attention backend and compare time and memory.

Run: python sdpa_backends.py
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

SHAPE = (1, 8, 2048, 64)  # batch, heads, seq, head_dim


def make_qkv():
    return [torch.randn(SHAPE, device="cuda", dtype=torch.float16) for _ in range(3)]


def time_backend(backend, qkv, iters=20):
    with sdpa_kernel(backend):
        F.scaled_dot_product_attention(*qkv)           # warm-up / raises if unsupported
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            F.scaled_dot_product_attention(*qkv)
        end.record()
        torch.cuda.synchronize()
    peak_mb = (torch.cuda.max_memory_allocated() - base) / 2**20
    return start.elapsed_time(end) / iters, peak_mb


def kernel_names(qkv):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        F.scaled_dot_product_attention(*qkv)
        torch.cuda.synchronize()
    return sorted({e.key for e in prof.key_averages() if e.self_device_time_total > 0})


def main():
    qkv = make_qkv()
    for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH):
        try:
            ms, mb = time_backend(backend, qkv)
            print(f"{backend.name:20s} ok   {ms:7.3f} ms  extra peak {mb:7.1f} MiB")
        except RuntimeError as err:
            print(f"{backend.name:20s} FAIL {str(err).splitlines()[0][:90]}")
    print("default dispatch kernels:", kernel_names(qkv))


if __name__ == "__main__":
    main()
