# Chapter 3, GPU Architecture Through a Systems Lens
# Section: Extracting performance from a GPU > Watching the ridge point move
# Listing 2 of 2: compute FLOP and byte counts for a given T and print the achieved rates.
# Fragment: it uses H, W, and bench() from 06_ridge_point_bench.py, so it cannot run alone.
# To run the pair as one program:
#   cat 06_ridge_point_bench.py 07_ridge_point_report.py | python -
# Needs PyTorch with CUDA support and an NVIDIA GPU. The output the chapter reports is in
# outputs/07_ridge_point_report.txt.
# The code below this header is exactly as printed in the chapter.

def report(T):
    dt = bench(T)
    flops = 2 * T * H * H
    nbytes = 2 * (T * H + H * H + T * H)   # BF16 inputs and output
    print(f"T={T:5d} {dt*1e6:9.1f} us "
          f"{flops/dt/1e12:7.2f} TFLOP/s "
          f"{nbytes/dt/1e9:7.1f} GB/s "
          f"{flops/nbytes:7.1f} FLOP/byte")

for T in (1, 256, 4096):
    report(T)
