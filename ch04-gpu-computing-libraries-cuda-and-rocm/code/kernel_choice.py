# #ai-assisted with Claude (Anthropic) with human supervision
"""Show that changing a dimension or dtype makes cuBLAS pick another kernel.

Run: python kernel_choice.py
"""
import torch
from torch.profiler import ProfilerActivity, profile


def kernels_for(a, b):
    torch.matmul(a, b)  # warm-up outside the profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.matmul(a, b)
        torch.cuda.synchronize()
    return [(e.name, e.device_time) for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA]


def print_kernels(label, a, b):
    for name, us in kernels_for(a, b):
        print(f"{label:<18} {us:9.1f} us  {name[:60]}")


def rand(m, k, dtype):
    return torch.randn(m, k, device="cuda", dtype=dtype)


def main():
    torch.manual_seed(0)
    h = torch.float16
    print_kernels("fp16 4096", rand(4096, 4096, h), rand(4096, 4096, h))
    print_kernels("fp16 4097 (odd)", rand(4096, 4097, h), rand(4097, 4096, h))
    print_kernels("fp32 4096", rand(4096, 4096, torch.float32), rand(4096, 4096, torch.float32))
    w = rand(4096, 4096, h)
    print_kernels("fp16 w.T (view)", rand(4096, 4096, h), w.t())


if __name__ == "__main__":
    main()
