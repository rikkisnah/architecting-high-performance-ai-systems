# #ai-assisted with Claude (Anthropic) with human supervision
"""Show which cuBLAS/cuBLASLt calls PyTorch makes, via the library logs.

Run (logs go to stdout; the variables must be set before the process starts):
  CUBLASLT_LOG_LEVEL=5 python cublaslt_log.py 4096
  CUBLASLT_LOG_LEVEL=5 CUBLASLT_LOG_FILE=lt.%i.log python cublaslt_log.py 4097
Classic cuBLAS: CUBLAS_LOGINFO_DBG=1 CUBLAS_LOGDEST_DBG=stdout python ...
"""
import sys

import torch
import torch.nn.functional as F


def run_calls(n):
    x = torch.randn(n, 1024, device="cuda", dtype=torch.float16)
    w = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, device="cuda", dtype=torch.float16)
    for name, fn in (("matmul", lambda: x @ w), ("linear+bias", lambda: F.linear(x, w, b))):
        print(f"=== {name} M={n}", flush=True)
        fn()
        torch.cuda.synchronize()


def main():
    run_calls(int(sys.argv[1]) if len(sys.argv) > 1 else 4096)


if __name__ == "__main__":
    main()
