# Chapter 3: GPU Architecture Through a Systems Lens

## Summary

This chapter explains GPU hardware by following one operation, the general matrix multiply (GeMM) inside a transformer layer, from the memory that holds the weights to the matrix units and back. It first contrasts the CPU and GPU design choices, then introduces the CUDA programming model: kernels, grids, thread blocks, warps, streaming multiprocessors, and the four memory levels. The core of the chapter is an eight-step trace of a Llama 3.1 70B attention projection on an NVIDIA H100 SXM, with the FLOP counts, byte counts, and timings worked out at each boundary. The same multiplication is shown to be compute-bound at a batch of 4,096 tokens and bandwidth-bound at a single token, which gives a hardware explanation for the difference between prefill and decode. The trace is then turned into a diagnostic procedure, a way to compare GPU generations by which limits they raised, and a method for reading a specification sheet against a written workload envelope. Short CUDA and PyTorch listings, with output from a GeForce GTX 1650, back up the main points.

## What you will learn

- Why a GPU trades a few fast cores for many simple arithmetic lanes, and what kind of work benefits from that trade
- How kernels, grids, thread blocks, and warps map onto streaming multiprocessors, warp schedulers, and lanes
- How data moves through HBM, the L2 cache, shared memory, and registers, and why reuse at each level matters
- How to estimate FLOPs, bytes, arithmetic intensity, and the ridge point for a matrix multiplication, and decide whether it is compute-bound or bandwidth-bound
- How tiling, wave quantization, occupancy, numerical precision, and kernel fusion change delivered performance
- How to read profiler output and apply a symptom checklist to a slow workload
- How to compare GPU generations and read a specification sheet for a specific workload envelope

## Code in this folder

All listings are in [`code/`](code/), numbered in the order they appear in the chapter. Each file starts with a header comment that names the chapter and section, and the code below the header is exactly as printed. The CUDA listings are fragments: the chapter prints the kernels and a few host statements, not complete programs, so they are here for reading and do not build on their own. Output that the chapter reports is saved in [`code/outputs/`](code/outputs/); each output file starts with a short header, then the lines exactly as printed. All output came from a GeForce GTX 1650, so numbers on other GPUs will differ.

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `code/01_matmul_naive_launch.cu` | A simple matrix multiplication kernel where each thread computes one output element, plus the host-side launch with 16 x 16 thread blocks | Fragment, cannot run alone (no `main`, includes, or allocation) | CUDA toolkit and an NVIDIA GPU, once wrapped in a host program |
| `code/02_occupancy_waves.cu` | Asking the CUDA runtime for the SM count and thread blocks per SM, then computing resident thread blocks and waves | Fragment, cannot run alone (statements for the body of a host function; uses the kernel from listing 01). Reported output: `code/outputs/02_occupancy_waves.txt` | CUDA toolkit and an NVIDIA GPU, once wrapped in a host program |
| `code/03_scale_shift_tile.cu` | A kernel that stages one value per thread in shared memory, waits at a barrier, then does a few multiply-adds; used to show how warp scheduling hides memory latency | Fragment, cannot run alone (kernel only; the launch is given as a comment) | CUDA toolkit and an NVIDIA GPU, once wrapped in a host program |
| `code/04_kernel_fusion_epilogue.cu` | Bias add, GELU, and residual add as three kernels, then as one fused kernel | Fragment, cannot run alone (kernels only). Reported timings: `code/outputs/04_kernel_fusion_epilogue.txt` | CUDA toolkit and an NVIDIA GPU, once wrapped in a host program |
| `code/05_precision_check.py` | Checking BF16 and FP16 matrix multiplications against an FP32 reference with a relative-error limit | `python 05_precision_check.py`. Reported output: `code/outputs/05_precision_check.txt` | PyTorch with CUDA support, NVIDIA GPU |
| `code/06_ridge_point_bench.py` | Creates the weight matrix and defines the `bench()` timing function with warm-up and synchronization | Runs alone but prints nothing. Run it together with listing 07: `cat 06_ridge_point_bench.py 07_ridge_point_report.py \| python -` | PyTorch with CUDA support, NVIDIA GPU |
| `code/07_ridge_point_report.py` | Computes FLOPs and bytes for T = 1, 256, and 4,096 and prints achieved TFLOP/s, GB/s, and FLOP/byte | Fragment, cannot run alone (uses `H`, `W`, and `bench()` from listing 06). Run the pair as shown in the row above. Reported output: `code/outputs/07_ridge_point_report.txt` | PyTorch with CUDA support, NVIDIA GPU |
| `code/outputs/pytorch_profiler_table.txt` | The PyTorch Profiler columns the chapter shows for five T = 1 and three T = 4,096 multiplications | Output only. The chapter does not print the script that produced it | None |

## Study worksheet

Work through [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a hands-on lab, and answers.
