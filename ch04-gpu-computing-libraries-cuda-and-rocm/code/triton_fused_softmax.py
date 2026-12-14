# #ai-assisted with Claude (Anthropic) with human supervision
"""Triton from scratch, part 2: row softmax fused into one kernel (one program per row).

max, exp, sum and normalize all happen in registers; the row is read and written once.
Run:  python triton_fused_softmax.py
"""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=-float("inf"))
    numerator = tl.exp(x - tl.max(x, axis=0))  # subtract the row max for stability
    tl.store(out_ptr + row * n_cols + cols, numerator / tl.sum(numerator, axis=0), mask=mask)


def fused_softmax(x):
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    block = triton.next_power_of_2(n_cols)
    compiled = softmax_kernel[(n_rows,)](x, out, n_cols, BLOCK=block)
    return out, compiled, block


def main():
    x = torch.randn(8192, 1024, device="cuda")
    out, compiled, block = fused_softmax(x)
    print(f"grid=({x.shape[0]},) BLOCK={block} num_warps={compiled.metadata.num_warps}")
    print("max abs error vs torch:", (out - torch.softmax(x, -1)).abs().max().item(),
          "allclose:", torch.allclose(out, torch.softmax(x, -1)))
    traffic = 2 * x.numel() * 4  # one read + one write per element
    for name, fn in (("triton", lambda: fused_softmax(x)), ("torch ", lambda: torch.softmax(x, -1))):
        ms = triton.testing.do_bench(fn)
        print(f"{name}: {ms:.3f} ms  {traffic / ms * 1e-6:.1f} GB/s (ideal traffic)")
    reductions = [l for l in compiled.asm["ttir"].splitlines() if '"tt.reduce"' in l]
    print("tt.reduce ops in the one kernel:", len(reductions))
    print("ptx:", [l.strip() for l in compiled.asm["ptx"].splitlines() if l.startswith((".target", ".visible"))])


if __name__ == "__main__":
    main()
