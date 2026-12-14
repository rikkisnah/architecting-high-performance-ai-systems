# #ai-assisted with Claude (Anthropic) with human supervision
"""Dynamic batch sizes vs torch.compile: count compilations for four strategies.

Run:  python recompile_demo.py
Note: batch size 1 is always specialized by Dynamo, so even mark_dynamic
compiles twice when batch 1 is in the mix.
Reasons for each recompile:  TORCH_LOGS=recompiles python recompile_demo.py
"""
import os
import time

# One compile thread: Inductor's worker pool fails in some sandboxes.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch  # noqa: E402
import torch._dynamo  # noqa: E402
import torch._inductor.config  # noqa: E402
from torch._inductor.compile_fx import compile_fx  # noqa: E402

torch._inductor.config.fx_graph_cache = False  # keep timings honest: no disk-cache hits
BATCHES = [1, 2, 3, 4, 5, 6, 7, 8]
BUCKETS = [4, 8]
compile_count = 0


def counting_inductor(gm, example_inputs):
    """Inductor, plus a counter that ticks once per (re)compilation."""
    global compile_count
    compile_count += 1
    return compile_fx(gm, example_inputs)


def relu_double(x, w):
    return torch.relu(x @ w) * 2


def pad_to_bucket(x):
    bucket = next(b for b in BUCKETS if b >= x.shape[0])
    return torch.nn.functional.pad(x, (0, 0, 0, bucket - x.shape[0]))


def run_strategy(name, prepare, automatic_dynamic=True):
    global compile_count
    torch._dynamo.reset()
    torch._dynamo.config.automatic_dynamic_shapes = automatic_dynamic
    compile_count = 0
    compiled = torch.compile(relu_double, backend=counting_inductor)
    w = torch.randn(64, 64, device="cuda")
    start = time.perf_counter()
    for batch in BATCHES:
        compiled(prepare(torch.randn(batch, 64, device="cuda")), w)
    torch.cuda.synchronize()
    print(f"{name:<34} compilations={compile_count}  wall={time.perf_counter() - start:5.1f}s")


def mark_batch_dynamic(x):
    torch._dynamo.mark_dynamic(x, 0)
    return x


def main():
    torch.compile(lambda t: t + 1, backend=counting_inductor)(torch.ones(2, device="cuda"))  # warm-up
    print(f"batch sizes {BATCHES}, cache_size_limit={torch._dynamo.config.cache_size_limit}")
    run_strategy("static shapes (no auto-dynamic)", lambda x: x, automatic_dynamic=False)
    run_strategy("default (automatic dynamic)", lambda x: x)
    run_strategy("mark_dynamic on batch dim", mark_batch_dynamic)
    run_strategy(f"pad to buckets {BUCKETS}", pad_to_bucket, automatic_dynamic=False)


if __name__ == "__main__":
    main()
