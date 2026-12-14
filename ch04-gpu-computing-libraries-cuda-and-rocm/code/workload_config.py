# #ai-assisted with Claude (Anthropic) with human supervision
"""Step 1 of the chapter: write the workload down, then measure it.

Shows a WorkloadConfig dumped as JSON next to the result, and a
measure_step_time() that applies warm-up and a measurement window.
Run: python workload_config.py
"""
import json
import time
from dataclasses import asdict, dataclass, field

import torch


@dataclass
class WorkloadConfig:
    model_name: str = "mlp-1024x4096"
    batch_size: int = 64
    sequence_length: int = 1          # 1 = no sequence dimension
    hidden_size: int = 1024
    precision: str = "float16"
    warmup_steps: int = 10
    measure_steps: int = 50
    parallel_config: dict = field(default_factory=lambda: {"dp": 1, "tp": 1, "pp": 1})


def build_step(cfg):
    dtype = getattr(torch, cfg.precision)
    h = cfg.hidden_size
    model = torch.nn.Sequential(torch.nn.Linear(h, 4 * h), torch.nn.GELU(),
                                torch.nn.Linear(4 * h, h)).cuda().to(dtype)
    x = torch.randn(cfg.batch_size, h, device="cuda", dtype=dtype)
    return lambda: model(x)


def measure_step_time(step, cfg):
    for _ in range(cfg.warmup_steps):        # excluded: allocator, autotune, clocks
        step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(cfg.measure_steps):       # the measurement window
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / cfg.measure_steps * 1e3


def main():
    cfg = WorkloadConfig()
    ms = measure_step_time(build_step(cfg), cfg)
    result = {"config": asdict(cfg), "metric": {"step_time_ms": round(ms, 4)},
              "device": torch.cuda.get_device_name(), "torch": torch.__version__}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
