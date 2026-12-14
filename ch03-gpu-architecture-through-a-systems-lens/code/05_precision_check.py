# Chapter 3, GPU Architecture Through a Systems Lens
# Section: Extracting performance from a GPU > Using precision as a lever on every stage
# Listing: check a BF16 and an FP16 matrix multiplication against an FP32 reference.
# Complete script. Run: python 05_precision_check.py
# Needs PyTorch with CUDA support and an NVIDIA GPU. The output the chapter reports is in
# outputs/05_precision_check.txt.
# The code below this header is exactly as printed in the chapter.

import torch
torch.manual_seed(0)
H = 4096
X = torch.randn(H, H, device="cuda")
W = torch.randn(H, H, device="cuda")
torch.backends.cuda.matmul.allow_tf32 = False       # keep the reference true FP32
Y_ref = X @ W
LIMITS = {torch.bfloat16: 1e-2, torch.float16: 1e-3}  # about 3x the expected error
for dtype, limit in LIMITS.items():
    Y = (X.to(dtype) @ W.to(dtype)).float()
    rel_err = ((Y - Y_ref).norm() / Y_ref.norm()).item()
    max_err = (Y - Y_ref).abs().max().item()
    print(f"{str(dtype):15s} rel_err={rel_err:.2e}  max_abs_err={max_err:.3f}  limit={limit:.0e}")
    assert rel_err < limit, f"{dtype} drifted past {limit}"
