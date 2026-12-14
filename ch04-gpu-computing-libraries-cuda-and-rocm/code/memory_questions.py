# #ai-assisted with Claude (Anthropic) with human supervision
"""Answer four memory questions with PyTorch's CUDA memory APIs.

Run: python memory_questions.py
"""
import torch

MIB = 1024 ** 2


def snapshot(label):
    free, total = torch.cuda.mem_get_info()  # what nvidia-smi sees (whole device)
    stats = torch.cuda.memory_stats()
    return {
        "step": label,
        "allocated": torch.cuda.memory_allocated() / MIB,        # live tensors
        "reserved": torch.cuda.memory_reserved() / MIB,          # allocator cache
        "peak": torch.cuda.max_memory_allocated() / MIB,         # high-water mark
        "cuda_free": free / MIB,
        "alloc_retries": stats["num_alloc_retries"],             # pressure signal
    }


def print_table(rows):
    cols = list(rows[0])
    print("  ".join(f"{c:>13}" for c in cols))
    for row in rows:
        print("  ".join(f"{v:>13.1f}" if isinstance(v, float) else f"{v:>13}" for v in row.values()))


def main():
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    rows = [snapshot("start")]
    x = torch.randn(8192, 8192, device="cuda")                  # 256 MiB
    rows.append(snapshot("x alloc"))
    y = x @ x                                                   # cuBLAS may add workspace
    torch.cuda.synchronize()
    rows.append(snapshot("y = x @ x"))
    del y
    rows.append(snapshot("del y"))                              # reserved > allocated
    try:
        _ = torch.empty(64 * 1024 ** 3, device="cuda", dtype=torch.uint8)
    except torch.cuda.OutOfMemoryError:
        rows.append(snapshot("after OOM"))
        print(torch.cuda.memory_summary(abbreviated=True).splitlines()[0])
    print_table(rows)


if __name__ == "__main__":
    main()
