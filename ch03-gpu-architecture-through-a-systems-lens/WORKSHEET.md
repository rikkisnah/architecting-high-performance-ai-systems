# Chapter 3 Worksheet: GPU Architecture Through a Systems Lens

Use this worksheet after reading the chapter. Try every question and exercise before opening the answers at the end.

## Learning objectives

After completing this worksheet you should be able to:

1. Explain the design trade a GPU makes compared with a CPU, and why a dense matrix multiplication suits it.
2. Describe how a kernel launch becomes a grid of thread blocks, how thread blocks land on SMs, and how warps are scheduled.
3. Name the four memory levels and say what each contributes to keeping data close to the arithmetic.
4. Compute FLOPs, bytes, arithmetic intensity, ridge point, and ideal times for a GeMM, and classify it as compute-bound or bandwidth-bound.
5. Compute wave counts, wave quantization loss, and occupancy from tile sizes, SM counts, and register use.
6. Explain how precision, kernel fusion, and capacity change the result, and match profiler symptoms to causes.
7. Read a specification sheet against a workload envelope and size a serving replica.

## Key terms

| Term | Definition |
|---|---|
| SIMT | Single instruction, multiple threads: code written for one thread runs across many lanes in lockstep. |
| Throughput | How many operations finish per second when the GPU is kept fed. |
| Latency | How long one operation takes, for example the wait between asking HBM for a value and having it in a register. |
| Kernel | A function that runs on the GPU; every thread in a launch executes it. |
| Grid | The full set of thread blocks created by one kernel launch. |
| Thread block | A group of threads that run the same kernel code, can share data, and can wait for each other. |
| Tile | The rectangular piece of the output that one thread block computes. |
| Streaming multiprocessor (SM) | The hardware unit that runs thread blocks; a data center GPU has around a hundred. |
| Warp | A fixed group of 32 threads that the SM schedules together, one per lane. |
| Warp divergence | A branch that sends lanes of one warp down different paths, so each path runs in turn with the other lanes switched off. |
| HBM (global memory) | The GPU's main memory, where weights, activations, and the KV cache live. |
| Shared memory | A small, fast, programmer-controlled scratchpad inside each SM. |
| Coalescing | The 32 threads of a warp asking for 32 neighboring addresses, which lets memory deliver data efficiently. |
| Staging | Copying data from a slow, roomy memory level into a small, fast one so it can be reused. |
| Wave quantization | The loss from a last, partly filled wave of thread blocks that leaves some SMs idle. |
| Tensor Core | The specialized matrix unit that executes matrix multiply-accumulate instructions. |
| Occupancy | Resident warps on an SM as a fraction of the SM's maximum. |
| Epilogue | The last stage of a GeMM kernel, which converts the totals to the output format and writes the tile out. |
| Kernel fusion | Doing related work in the same kernel while the data is still close to the arithmetic. |
| Hierarchical Roofline model | The Roofline analysis repeated at each level of the memory hierarchy, not only at HBM. |

## Check your understanding

1. What does a CPU core spend its chip area on, and what does a GPU spend it on instead?
2. State the two rules about thread blocks that the chapter says drive almost everything else.
3. How many threads are in a warp on NVIDIA GPUs, and what are the equivalent group and its size on AMD CDNA GPUs?
4. List the four memory levels from the outside in and give the CUDA or AMD alternative name where the chapter supplies one.
5. Why does the chapter warn against using the SM count from a full chip architecture diagram for capacity arithmetic?
6. In the GeMM trace, why does L2 turn roughly 8.6 GB of requests into something close to 268 MB of HBM traffic?
7. The example kernel keeps BF16 inputs but FP32 running totals. Why?
8. A memory-bound kernel slows down after a compiler upgrade and its occupancy falls from 50 percent to 25 percent. The GeMM in the trace also runs at low occupancy but is fine. Explain the difference and the suggested fix for the first kernel.
9. Why does adding Tensor Core throughput do nothing for a decode step at T = 1, and which three levers remain?
10. Does a mixture-of-experts layer run different experts in different warps? Describe what a production kernel does and where the irregularity ends up.
11. Why is the H200 called the cleanest experiment in the lineup?
12. A specification sheet shows two Tensor Core numbers for the same format. Which one should you use for a model that has not been pruned, and why?

## Worked exercises

### Exercise 1: Cost of the training GeMM on paper

The running example multiplies X of shape [4,096 x 8,192] by W of shape [8,192 x 8,192] in BF16 on an H100 SXM (989 TFLOP/s dense BF16, 3.35 TB/s HBM bandwidth).

a. Compute the FLOP count using 2 x M x N x K.
b. Compute the bytes for X, W, and Y, and the total.
c. Compute the arithmetic intensity and the H100 ridge point. Which side of the ridge is the GeMM on?
d. Compute the ideal arithmetic time and the ideal data movement time.

### Exercise 2: Waves and wave quantization

The output Y [4,096 x 8,192] is cut into 128 x 128 tiles, one thread block per tile, and one thread block fits per SM on a GPU with 132 SMs.

a. How many thread blocks are in the grid?
b. How many full waves run, and how many thread blocks are in the last wave?
c. What fraction of SM time is lost in this launch?
d. Repeat b and c for a grid of only 200 thread blocks.

### Exercise 3: Occupancy from register use

An H100 SM has a 256 KB register file, which is 65,536 32-bit registers, and at most 64 resident warps.

a. A kernel uses 64 registers per thread. How many threads and warps can be resident, and what is the occupancy?
b. A compiler update raises the kernel to 128 registers per thread. Recompute.

### Exercise 4: The same GeMM at decode, T = 1

Change the batch to a single token, so Y[1 x 8,192] = X[1 x 8,192] x W[8,192 x 8,192].

a. Compute the FLOP count.
b. W is still 134 MB. Estimate the arithmetic intensity.
c. Compute the time to stream W at 3.35 TB/s and the time for the arithmetic at 989 TFLOP/s.
d. What fraction of the time are the Tensor Cores idle?

### Exercise 5: Sizing a serving replica from the sample envelope

The sample envelope serves Llama 3.1 70B (80 layers, 8 key-value heads, 128 dimensions per head, 2 bytes per value) to 16 concurrent conversations of 8,192 tokens each. Weights are 140 GB in BF16 or 70 GB in FP8. Add 10 percent headroom.

a. Compute the KV cache per token and for the whole replica.
b. Compute the memory the replica needs in BF16 and in FP8.
c. With FP8 weights split over two H100s at 3.35 TB/s, compute the per-token floor from reading the weights and the KV cache. Does it sit under the 25 ms target?
d. How many 180 GB B200 GPUs does the FP8 replica need, and what does that remove from the critical path?

## Hands-on lab

**Goal:** watch the ridge point move on your own GPU, using the chapter's own script.

**You need:** an NVIDIA GPU and PyTorch with CUDA support.

1. From the `code/` folder, run the two-part ridge point script:

   ```bash
   cat 06_ridge_point_bench.py 07_ridge_point_report.py | python -
   ```

2. Compare your three lines with the GTX 1650 output in `code/outputs/07_ridge_point_report.txt`. Confirm that the last column (FLOP/byte) is the same on your GPU, and explain why it must be.
3. Look up your GPU's memory bandwidth and its peak throughput for the format the library actually used, then compute its ridge point. For each value of T, say which side of the ridge it falls on.
4. For T = 1, compute achieved GB/s as a percentage of your GPU's memory bandwidth. For the largest T, compute achieved TFLOP/s as a percentage of the arithmetic peak.
5. Edit the tuple in the last loop to try other values of T and find roughly where throughput stops rising. That is where your GPU becomes full.
6. Run `python 05_precision_check.py` and compare your relative errors with `code/outputs/05_precision_check.txt`. Check that the BF16 error is larger than the FP16 error, as the chapter explains.
7. Optional, if you have the CUDA toolkit and are comfortable writing a small host program: wrap `02_occupancy_waves.cu` together with the kernel in `01_matmul_naive_launch.cu` and compare the SM count, thread blocks per SM, and waves on your GPU with `code/outputs/02_occupancy_waves.txt`.

Write down the GPU model, driver, and PyTorch version next to your results so the run can be compared later.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. A CPU spends its area on a few large cores with big caches and branch predictors, all aimed at finishing one instruction stream quickly. A GPU spends most of its area on arithmetic lanes and keeps thousands of threads in flight so that some always have work ready while others wait for memory.
2. Threads inside one thread block can share data and wait for one another. Thread blocks must stay independent, so the hardware can run them in any order on any part of the GPU.
3. 32 threads. AMD CDNA GPUs use groups of 64 called wavefronts.
4. HBM (global memory in CUDA), the L2 cache, shared memory (local data share, LDS, on AMD), and registers.
5. Vendors switch off some SMs to improve manufacturing yield, so the product has fewer than the full design. The full GH100 design has 144 SMs but the H100 SXM enables 132. Capacity arithmetic should use the product specification.
6. Many thread blocks want the same data. Every thread block in the same row of tiles needs the same strip of X, and every thread block in the same column needs the same strip of W. L2 is shared by all SMs, so it serves repeated requests without reading HBM again.
7. Each output element sums 8,192 products, and BF16 would lose real accuracy over that many terms, so the accumulation is kept in FP32.
8. Occupancy describes how resources are allocated, not how well the Tensor Cores perform. A memory-bound kernel does little work per load, so it needs many resident warps to keep enough loads in flight; halving the resident warps means it can no longer keep HBM busy. The GeMM does a lot of arithmetic between memory operations and uses double buffering, so its Tensor Cores stay busy at low occupancy. The fix for the first kernel is to cap register use, for example with `__launch_bounds__`, not to buy a larger GPU.
9. At T = 1 each weight is used once per token, so the kernel sits at about 1 FLOP/byte, far left of the ridge, and waits on bytes. The remaining levers change the bytes: more HBM bandwidth, fewer bytes per weight through quantization, or more tokens per weight load through batching.
10. No. A production MoE kernel first groups tokens by expert and then runs one ordinary GeMM per expert, so every warp inside each GeMM sees uniform tiled work. The irregularity moves to the gather and scatter around the GeMMs, where it costs memory bandwidth and not Tensor Core cycles.
11. It keeps the H100's compute architecture and changes only the memory, from 80 GB of HBM3 at 3.35 TB/s to 141 GB of HBM3e at 4.8 TB/s. Bandwidth-bound or capacity-bound work improves or starts to fit, and compute-bound work does not move.
12. The dense (smaller) number. The larger one assumes structured sparsity and applies only if the model has been pruned to the 2:4 pattern.

### Worked exercises

**Exercise 1**

a. 2 x 4,096 x 8,192 x 8,192 = about 550 GFLOP (549.8 x 10^9).
b. X: 4,096 x 8,192 x 2 bytes = about 67 MB. W: 8,192 x 8,192 x 2 bytes = about 134 MB. Y: about 67 MB. Total: about 268 MB.
c. 550 GFLOP / 268 MB = about 2,050 FLOP/byte. Ridge point: 989 TFLOP/s / 3.35 TB/s = about 295 FLOP/byte. The GeMM is well to the right of the ridge, so it should be compute-bound.
d. Arithmetic: 550 GFLOP / 989 TFLOP/s = about 0.56 ms. Data movement: 268 MB / 3.35 TB/s = about 0.08 ms.

**Exercise 2**

a. (4,096 / 128) x (8,192 / 128) = 32 x 64 = 2,048 thread blocks.
b. 2,048 / 132 = 15.5, so 15 full waves (1,980 thread blocks) and a last wave of 68, which leaves 64 SMs idle.
c. 16 waves offer 16 x 132 = 2,112 SM slots and 2,048 are used, so 64 / 2,112 = about 3 percent is lost.
d. One full wave of 132 and a second wave of 68. Used: 200 of 264 slots, about 76 percent, so about 24 percent is lost. The same tail costs far more when there are few waves.

**Exercise 3**

a. 65,536 / 64 = 1,024 threads = 32 warps. Occupancy = 32 / 64 = 50 percent.
b. 65,536 / 128 = 512 threads = 16 warps. Occupancy = 16 / 64 = 25 percent.

**Exercise 4**

a. 2 x 1 x 8,192 x 8,192 = about 134 MFLOP.
b. About 134 MFLOP over about 134 MB (W dominates; X and Y are tiny) gives about 1 FLOP/byte, far left of the 295 FLOP/byte ridge.
c. Streaming: 134 MB / 3.35 TB/s = about 40 microseconds. Arithmetic: 134 MFLOP / 989 TFLOP/s = about 0.14 microseconds.
d. 0.14 / 40 is about 0.35 percent busy, so the Tensor Cores are idle more than 99 percent of the time.

**Exercise 5**

a. Per token: 2 x 80 x 8 x 128 x 2 bytes = 327,680 bytes, about 320 KB. Tokens: 16 x 8,192 = 131,072. Total: about 43 GB.
b. BF16: (140 + 43) x 1.1 = about 200 GB. FP8: (70 + 43) x 1.1 = about 125 GB.
c. Each GPU reads half of the 70 GB of weights per token: 35 GB / 3.35 TB/s = about 10 ms. Half of the 43 GB KV cache adds 21.5 GB / 3.35 TB/s = about 6 ms. The floor is about 16 ms per token, which is under the 25 ms target. It is a ceiling calculation, not an expected result.
d. One. 125 GB fits in 180 GB, so the replica needs no all-reduce between GPUs. The BF16 replica at about 200 GB would need two.

### Hands-on lab notes

- The FLOP/byte column depends only on T and H, so it matches the reference output on every GPU: 1.0, 240.9, and 2,048.0.
- On the reference GTX 1650, about 3 TFLOP/s of FP32 arithmetic and 192 GB/s of bandwidth give a ridge point of about 15 FLOP/byte. T = 1 reached 118 GB/s, about 60 percent of bandwidth, with about 4 percent of the arithmetic peak. T = 256 and T = 4,096 both reached about 1.5 TFLOP/s, which shows the GPU was already full at T = 256.
- The reference GPU has no native BF16, so the library converted to FP32 and used CUDA cores. On a GPU with BF16 Tensor Core support the kernel names and throughput will be very different.
- In the precision check on the reference GPU, BF16 showed a relative error of 2.88e-03 and FP16 3.60e-04, a ratio of about eight, in line with BF16 keeping fewer fraction bits than FP16.

</details>
