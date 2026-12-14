# #ai-assisted with Claude (Anthropic) with human supervision
"""Triton from scratch, part 3: tiled fp16 matmul with tl.dot and a small autotune.

Each program computes one BLOCK_M x BLOCK_N tile of C, looping over K in BLOCK_K steps.
Run:  python triton_matmul.py
"""
import torch
import triton
import triton.language as tl

CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=2),
]


@triton.autotune(configs=CONFIGS, key=["M", "N", "K"])
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)  # accumulate in fp32
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :], mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16), mask=mask)


def matmul(a, b):
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    return c, matmul_kernel[grid](a, b, c, M, N, K)


def main():
    M = N = K = 1024
    a, b = (torch.randn(M, K, device="cuda", dtype=torch.float16) for _ in range(2))
    c, compiled = matmul(a, b)
    ref = a @ b
    print("autotune picked:", matmul_kernel.best_config)
    print("grid:", (triton.cdiv(M, matmul_kernel.best_config.kwargs["BLOCK_M"]),
                    triton.cdiv(N, matmul_kernel.best_config.kwargs["BLOCK_N"])))
    print("max abs error vs torch:", (c.float() - ref.float()).abs().max().item(),
          "allclose(atol=1e-1):", torch.allclose(c, ref, atol=1e-1, rtol=1e-2))
    for name, fn in (("triton", lambda: matmul(a, b)), ("torch ", lambda: a @ b)):
        ms = triton.testing.do_bench(fn)
        print(f"{name}: {ms:.3f} ms  {2 * M * N * K / ms * 1e-6:.0f} GFLOP/s")
    ptx = compiled.asm["ptx"].splitlines()
    for opcode in ("mma.sync", "fma.rn"):  # the GTX 1650 (TU117) has no tensor cores
        print(f"PTX lines with {opcode}:", sum(opcode in l for l in ptx))


if __name__ == "__main__":
    main()
