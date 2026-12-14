# #ai-assisted with Claude (Anthropic) with human supervision
"""Triton from scratch, part 1: vector add. Verify, benchmark, inspect generated code.

Run:  python triton_vector_add.py
"""
import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n  # last program may run past the end
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def launch_add(x, y, out):
    grid = (triton.cdiv(x.numel(), BLOCK),)
    return grid, add_kernel[grid](x, y, out, x.numel(), BLOCK=BLOCK)


def show_generated_code(compiled):
    print("asm keys:", sorted(compiled.asm.keys()))
    ops = [l.split(" loc(")[0] for l in compiled.asm["ttir"].splitlines() if "tt." in l or "arith.addf" in l]
    print("ttir ops:", *ops[:3], sep="\n   ")
    ptx = compiled.asm["ptx"].splitlines()
    print("ptx:", [l.strip() for l in ptx if l.startswith((".target", ".visible"))])


def main():
    n = 1 << 24
    x, y = (torch.randn(n, device="cuda") for _ in range(2))
    out = torch.empty_like(x)
    grid, compiled = launch_add(x, y, out)
    print(f"grid={grid} BLOCK={BLOCK} num_warps={compiled.metadata.num_warps}")
    print("max abs error vs torch:", (out - (x + y)).abs().max().item(), "allclose:", torch.allclose(out, x + y))
    for name, fn in (("triton", lambda: launch_add(x, y, out)), ("torch ", lambda: torch.add(x, y, out=out))):
        ms = triton.testing.do_bench(fn)
        print(f"{name}: {ms:.3f} ms  {3 * n * 4 / ms * 1e-6:.1f} GB/s")
    show_generated_code(compiled)


if __name__ == "__main__":
    main()
