# #ai-assisted with Claude (Anthropic) with human supervision
"""torch.profiler on a small fp16 model with labelled phases; exports a Chrome trace.

Run: python internal_profiler.py   (open outputs/trace.json in ui.perfetto.dev)
"""
import os

import torch
from torch.profiler import ProfilerActivity, profile, schedule
from torch.profiler import record_function as phase

TRACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "trace.json")


def build_model():
    model = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.GELU(),
                                torch.nn.Linear(4096, 1024)).cuda().half()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    return model, opt, torch.randn(64, 1024, device="cuda", dtype=torch.float16)


def train_step(model, opt, x):
    with phase("forward"):
        loss = model(x).float().pow(2).mean()
    with phase("backward"):
        loss.backward()
    with phase("optimizer_step"):
        torch.cuda.nvtx.range_push("sgd")      # also visible to Nsight if attached
        opt.step()
        opt.zero_grad()
        torch.cuda.nvtx.range_pop()


def main():
    model, opt, x = build_model()
    sched = schedule(wait=1, warmup=2, active=3)   # skip 1, warm 2, record 3 steps
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True, schedule=sched) as prof:
        for _ in range(6):
            train_step(model, opt, x)
            torch.cuda.synchronize()
            prof.step()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=8,
                                    max_name_column_width=48))
    prof.export_chrome_trace(TRACE)


if __name__ == "__main__":
    main()
