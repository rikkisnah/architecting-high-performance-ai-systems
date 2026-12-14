# #ai-assisted with Claude (Anthropic) with human supervision
"""conv + bias + relu as ONE cuDNN graph-API plan (cudnn-frontend) vs unfused PyTorch.

Run: PYTHONPATH=<dir with nvidia-cudnn-frontend> python cudnn_fusion.py
"""
import cudnn
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

N, C, K, HW = 8, 16, 32, 32
HALF, FLOAT = cudnn.data_type.HALF, cudnn.data_type.FLOAT


def build_fused_graph(handle):
    g = cudnn.pygraph(handle=handle, io_data_type=HALF,
                      intermediate_data_type=FLOAT, compute_data_type=FLOAT)
    x = g.tensor(name="X", dim=[N, C, HW, HW], stride=[C*HW*HW, 1, C*HW, C], data_type=HALF)
    w = g.tensor(name="W", dim=[K, C, 3, 3], stride=[C*9, 1, C*3, C], data_type=HALF)
    b = g.tensor(name="B", dim=[1, K, 1, 1], stride=[K, 1, K, K], data_type=HALF)
    y = g.relu(input=g.bias(input=g.conv_fprop(image=x, weight=w, padding=[1, 1],
               stride=[1, 1], dilation=[1, 1], compute_data_type=FLOAT), bias=b))
    y.set_output(True)
    g.build([cudnn.heur_mode.A])
    return g, (x, w, b, y)


def count_kernels(fn):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return len(names), [n[:60] for n in names]  # first 60 chars keep the book readable


def main():
    print("cudnn-frontend", cudnn.__version__, "backend", cudnn.backend_version())
    x, w, b = (torch.randn(s, device="cuda", dtype=torch.float16).contiguous(memory_format=m)
               for s, m in (((N, C, HW, HW), torch.channels_last), ((K, C, 3, 3), torch.channels_last),
                            ((1, K, 1, 1), torch.contiguous_format)))
    handle = cudnn.create_handle()
    graph, (tx, tw, tb, ty) = build_fused_graph(handle)
    y = torch.empty(N, K, HW, HW, device="cuda", dtype=torch.float16, memory_format=torch.channels_last)
    ws = torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    run = lambda: graph.execute({tx: x, tw: w, tb: b, ty: y}, ws, handle=handle)
    print("fused plan:", graph.get_plan_name_at_index(0))
    print("fused kernels:", count_kernels(run))
    ref = F.relu(F.conv2d(x, w, b.flatten(), padding=1))
    print("max |fused - torch| =", (y.float() - ref.float()).abs().max().item())
    print("unfused kernels:", count_kernels(lambda: F.relu(F.conv2d(x, w, b.flatten(), padding=1))))


if __name__ == "__main__":
    main()
