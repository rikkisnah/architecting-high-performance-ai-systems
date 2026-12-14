# Chapter 4 Worksheet: GPU Computing Libraries: CUDA and ROCm

Use this worksheet after reading the chapter. Try every question and exercise before opening the answers at the end.

## Learning objectives

After completing this worksheet you should be able to:

1. Name the seven layers of the GPU software stack and say which layer to inspect first for a given failure.
2. Explain why a framework operation is a request, and list what determines the kernel that runs.
3. Time GPU work correctly, read PyTorch's memory counters, and judge when CUDA Graphs help.
4. Separate what TorchDynamo does from what TorchInductor does, and recognize graph breaks, guard failures, and recompiles.
5. Describe how cuBLASLt, cuDNN, and FlashAttention reduce work or data movement, and choose a library for a job.
6. Map CUDA components to their ROCm counterparts and name the five levels of portability.
7. Explain how NCCL runs an all-reduce, read its start-up log, and convert algorithm bandwidth to bus bandwidth.
8. Build a compatibility inventory, pin a validated set, and follow the six-step outside-in profiling method.

## Key terms

| Term | Definition |
|---|---|
| Dispatcher | The framework component that picks an implementation of an operation for the active backend. |
| Eager execution | Dispatching each operation as Python reaches it. |
| Compiled execution | Letting `torch.compile` capture a region and emit fewer, larger kernels. |
| Stream | An ordered queue of GPU work; one stream runs in order, different streams may overlap. |
| Caching allocator | PyTorch's allocator, which keeps freed GPU blocks for reuse instead of returning them to the driver each time. |
| Reserved memory | Memory the allocator holds, including freed blocks kept for reuse; not the same as memory in live tensors. |
| CUDA Graph | A captured sequence of kernels and their dependencies that can be replayed with far less launch overhead. |
| Guard | A recorded assumption that must stay true for compiled code to be reused. |
| Graph break | A point where TorchDynamo hands control back to Python, splitting the captured region. |
| TorchDynamo | The part of `torch.compile` that captures PyTorch operations into a graph and records guards. |
| TorchInductor | The part of `torch.compile` that generates GPU code from the captured graph. |
| Triton | A language and compiler for writing GPU kernels in terms of blocks of data. |
| StableHLO | The stable operation set that JAX lowers a program to before handing it to XLA. |
| GEMM | The BLAS general matrix multiply, C = alpha x op(A) x op(B) + beta x C. |
| Epilogue | Work fused into the end of a GEMM kernel, such as a bias add. |
| Online softmax | Keeping a running maximum and running sum across blocks so a tiled softmax stays numerically correct. |
| HIP | ROCm's programming model and runtime, deliberately similar to CUDA. |
| Collective | An operation that moves data between GPUs, and often reduces it, described by its result and not its route. |
| All-reduce | A collective that sums one tensor across every rank and gives every rank the sum. |
| Bus bandwidth (busbw) | Algorithm bandwidth with a correction applied so the result can be compared with link speed. |

## Check your understanding

1. List the seven layers of the stack from top to bottom.
2. On an AMD ROCm build of PyTorch, what is the backend called, and why?
3. What does wrapping a GPU call in `time.time()` actually measure? Name two ways to measure the real GPU time.
4. What does `CUDA_LAUNCH_BLOCKING=1` do, and why should you never benchmark with it set?
5. After deleting a large tensor, "allocated" drops but "reserved" does not. Why?
6. Name three conditions under which CUDA Graphs help, and say what they do not do.
7. A compiled function contains `if x.sum() > 0:`. What happens during capture, and how does the chapter fix it?
8. In the cuBLASLt log, what do `epilogue=EPILOGUE_BIAS` and `numSplitsK=3` each tell you?
9. FlashAttention produces the same numbers as standard attention. How does it move so much less data?
10. A colleague says a model "runs on" a new platform. According to the chapter, what question should you ask, and why?
11. Which two lines in the NCCL start-up log tell you that neither InfiniBand SHARP nor NVLink SHARP is available?
12. `nvidia-smi` reports a CUDA version. Why might that not be the CUDA runtime your Python process uses?

## Worked exercises

### Exercise 1: How wrong is the unsynchronized timer?

The timing script reports 0.173 ms for `time.time()` without synchronization, 1166.395 ms with synchronization, and 1235.525 ms with CUDA events, for three chained matrix multiplications.

a. By what factor does the unsynchronized timer understate the work, compared with the synchronized one?
b. What is the unsynchronized number really measuring?

### Exercise 2: Reading the memory table

The memory script printed these rows (MiB):

| step | allocated | reserved | peak |
|---|---|---|---|
| x alloc | 256.0 | 256.0 | 256.0 |
| y = x @ x | 520.1 | 532.0 | 520.1 |
| del y | 264.1 | 532.0 | 520.1 |
| after OOM | 264.1 | 276.0 | 520.1 |

a. After `del y`, how much reserved memory is not held by live tensors?
b. How much more than `x` is still allocated after `del y`, and what does the chapter attribute it to?
c. How much did reserved memory fall after the failed 64 GiB request, and why?

### Exercise 3: Launch overhead recovered by CUDA Graphs

For 150 small kernels, eager execution took 1.550 ms per iteration and graph replay 0.182 ms. For one 4,096 x 4,096 FP16 matrix multiplication the figures were 390.445 ms and 387.606 ms.

a. Compute the speedup in each case.
b. Estimate the time saved per kernel in the first case.
c. Explain why the second case shows no real gain.

### Exercise 4: Bus bandwidth from algorithm bandwidth

For an all-reduce over n ranks, busbw = algbw x 2(n - 1) / n.

a. Compute the correction factor for the eight-GPU sweep in the chapter's nccl-tests command.
b. Compute it for two ranks.
c. If a run on eight GPUs reported an algbw of 100 GB/s (an example value chosen for this exercise, not a figure from the chapter), what is the busbw?

### Exercise 5: Bounding the gain from one kernel

The chapter states that a kernel taking 5 percent of step time cannot give a 2x speedup however much it is improved.

a. If that kernel became infinitely fast, what would the overall speedup be?
b. In the scaled dot-product attention comparison, the math path used about 304 MiB of extra peak memory and the memory-efficient kernel about 2 MiB for a 2,048-token sequence. What is the ratio, and what does it illustrate?

## Hands-on lab

**Goal:** practice the measurement habits from the chapter on your own GPU and compare with the captured output.

**You need:** an NVIDIA GPU, Python 3.10 or newer, and PyTorch 2.x with CUDA support. Run everything from the `code/` folder.

1. **Record the environment.** Run `python compat_inventory.py` and save the JSON. Compare it with `outputs/compat_inventory.txt`. Note your compute capability and whether it appears in `arch_list`.
2. **Time GPU work three ways.** Run `python cpu_gpu_timing.py`. Compare the three lines with `outputs/cpu_gpu_timing.txt` and compute the ratio between the unsynchronized and synchronized times on your GPU.
3. **Ask the four memory questions.** Run `python memory_questions.py`. For each row, state which column changed and why, then compare with `outputs/memory_questions.txt`.
4. **See the library choose a kernel.** Run `python kernel_choice.py`. Write down the kernel name on each row and what differs between the rows (data type, odd dimension, layout). Compare with `outputs/kernel_choice.txt`.
5. **Measure launch overhead.** Run `python cuda_graph_demo.py`. Does your GPU show the same pattern as `outputs/cuda_graph_demo.txt`, with a large gain for many small kernels and none for one large kernel?
6. **Look inside the compiler.** Run `python compile_demo.py`, then `python graph_break_demo.py` and `python recompile_demo.py`. Identify the fused Triton kernel name, the number of graphs before and after the `torch.where` fix, and the number of compilations for each shape strategy.
7. **Profile a step.** Run `python internal_profiler.py`. Read the table for the operators and kernels with the largest share of GPU time. Note that the script overwrites `outputs/trace.json`; open it at https://ui.perfetto.dev and find where the CPU finishes issuing work and where the GPU finishes executing it.
8. **Save a workload record.** Run `python workload_config.py` and keep the JSON next to your notes.

If your GPU has compute capability 8.0 or newer, also run `python sdpa_backends.py` and check which attention backends now succeed. The reference GPU could not run the FlashAttention or cuDNN attention backends.

## Answers

<details>
<summary>Show answers</summary>

### Check your understanding

1. Framework, compiler, runtime, optimized libraries, communication libraries, driver, hardware.
2. It is also called `cuda`, on purpose, so that model code does not have to change. The name is the same but the binaries are different.
3. It measures how long it took to enqueue the work, because a kernel launch returns before the GPU has finished or even started. To measure the work, call `torch.cuda.synchronize()` before reading the clock, or use CUDA events, which are recorded on the GPU's own stream.
4. It makes everything synchronous, so an error's stack trace points at the call that caused it instead of a later synchronization point. It also changes performance, so timings taken with it set do not describe a normal run.
5. The caching allocator keeps the freed block for reuse instead of returning it to the driver, so it still counts as reserved even though no live tensor holds it.
6. They help when the work repeats, the shapes are stable, and the timeline shows launch-bound gaps. They do not make a slow kernel faster; they make submitting an already chosen set of kernels cheaper.
7. Python needs a concrete boolean, and Dynamo cannot know the value without running the GPU work, so it stops tracing and splits the function into two graphs (a graph break). Replacing the branch with `torch.where`, which computes both branches and selects, keeps the function in one graph.
8. `epilogue=EPILOGUE_BIAS` confirms the bias add was fused into the GEMM instead of launched as a separate kernel. `numSplitsK=3` shows the library split the K dimension across thread blocks and reduced afterward, because the small-batch output had too few tiles to fill the GPU.
9. It splits Q, K, and V into blocks sized for the SM's shared memory and processes one block at a time, using a running maximum and running sum (online softmax) so the result stays correct. The N by N score matrix is never built in HBM, and the backward pass recomputes blocks instead of storing them.
10. Ask which of the five portability levels was tested: source, operator, build, performance, or operational. Source portability is the easiest to show and the least useful on its own.
11. `0 CollNet devices` (no SHARP over InfiniBand) and `0 nvls channels` (no NVLink SHARP). The line `Using network Socket` also shows that no InfiniBand device was found.
12. `nvidia-smi` shows the driver and the newest CUDA level that driver supports. Prebuilt PyTorch wheels bring their own runtime and rely only on the host driver, so the runtime in use is the one bundled with the framework.

### Worked exercises

**Exercise 1**

a. 1166.395 / 0.173 = about 6,700 times.
b. Only the time the CPU needed to queue the three launches. The GPU was still working, or had barely begun, when the clock was read.

**Exercise 2**

a. 532.0 - 264.1 = 267.9 MiB is cached by the allocator for reuse.
b. 264.1 - 256.0 = about 8 MiB, which the chapter identifies as workspace that cuBLAS kept.
c. 532.0 - 276.0 = 256 MiB. The allocator freed its cached blocks and retried once before giving up, which is also why `alloc_retries` reads 1.

**Exercise 3**

a. 1.550 / 0.182 = about 8.5x for the small kernels. 390.445 / 387.606 = about 1.01x for the matrix multiplication, which the chapter says to read as about equal.
b. (1.550 - 0.182) ms / 150 = about 9 microseconds saved per kernel.
c. There is only one launch to remove, and the kernel itself takes almost all of the time. Graphs reduce submission cost, not kernel run time.

**Exercise 4**

a. 2 x (8 - 1) / 8 = 1.75.
b. 2 x (2 - 1) / 2 = 1.0.
c. 100 GB/s x 1.75 = 175 GB/s.

**Exercise 5**

a. The remaining 95 percent of the step is unchanged, so the speedup is 1 / 0.95 = about 1.05x, far short of 2x. This is why the last profiling step returns to the end-to-end metric.
b. 304 / 2 = about 150. It is the N-squared cost of building the full score matrix made visible in memory.

### Hands-on lab notes

Reference results from the GTX 1650 used for the captured output:

- Timing: 0.173 ms without synchronization, 1166.395 ms with synchronization, 1235.525 ms with CUDA events.
- Kernel choice: four rows, four different kernels. FP16 to FP32 changed the kernel family, a dimension of 4,097 selected a smaller 32 by 128 tile, and transposing the weight changed the layout suffix from `nn` to `tn`.
- CUDA Graphs: about 8.5x for 150 small kernels and about 1.01x for one large matrix multiplication.
- Compiler: the fused kernel is `triton_poi_fused_add_mul_relu_0`. The data-dependent `if` gave 2 graphs and 1 graph break; the `torch.where` version gave 1 graph and 0 breaks. Compilations were 8 for static shapes and 2 for each of the other three strategies.
- Profiler: matrix multiplications (`aten::mm` and `aten::addmm`) took most of the GPU time. In the exported trace the CPU finished issuing the step in about 3 ms while the GPU worked until about 17 ms.
- Your kernel names and timings will differ. On a GPU with Tensor Cores expect different kernel families and a different ordering of the timings.

</details>
