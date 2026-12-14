# Chapter 4, GPU Computing Libraries: CUDA and ROCm
# Section: Using the optimized libraries > Multiplying matrices with cuBLAS and cuBLASLt
# Listing: run a bias-add linear layer with cuBLASLt logging on, at two batch sizes.
# Runs ../cublaslt_log.py, so start it from the code/ folder. Needs PyTorch with CUDA
# support and an NVIDIA GPU. Captured log lines are in ../outputs/cublaslt_log.txt.
# The command below this header is exactly as printed in the chapter.

CUBLASLT_LOG_LEVEL=5 python cublaslt_log.py 4096
CUBLASLT_LOG_LEVEL=5 python cublaslt_log.py 64
