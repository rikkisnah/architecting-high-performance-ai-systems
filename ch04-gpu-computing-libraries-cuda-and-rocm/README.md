# Chapter 4: GPU Computing Libraries: CUDA and ROCm

## Summary

This chapter maps the software that sits between a line of framework code and the GPU hardware. It presents the stack as seven layers (framework, compiler, runtime, optimized libraries, communication libraries, driver, hardware) and follows one PyTorch linear operation down through them to show that an operation is a request, and that the kernel that actually runs depends on shape, data type, layout, library version, and GPU. It then covers the CUDA runtime behaviors that affect everyday work (asynchronous execution, memory ownership, CUDA Graphs), three compiler paths (`torch.compile`, Triton, XLA), and the tuned libraries (cuBLAS and cuBLASLt, cuDNN, plus the FlashAttention algorithm). AMD's ROCm and HIP are mapped onto the same responsibilities, with five levels of portability to test. The chapter closes with collectives in NCCL and RCCL, version compatibility and how to record and pin it, and an outside-in profiling method that ends in a table matching symptoms to layers. Every point is backed by a short script with captured output.

## What you will learn

- Which of the seven software layers owns a given decision, and where to look first when something is slow or broken
- Why wall-clock timing around a GPU call is misleading, and how to time GPU work with synchronization or CUDA events
- How to read PyTorch's memory counters and when CUDA Graphs help
- What TorchDynamo and TorchInductor each do, how to spot graph breaks and recompiles, and how Triton and XLA fuse operations
- How cuBLASLt, cuDNN, and FlashAttention choose or avoid work, and how to pick a library for a job
- How NCCL chooses between ring, tree, and in-network reduction, and how to read its log and test the path with nccl-tests
- How to record a compatibility inventory, pin a validated set of versions, and profile from the end-to-end metric down to one kernel

## Code in this folder

[`code/`](code/) is a complete copy of the chapter's scripts, with the output captured from each run in [`code/outputs/`](code/outputs/). The chapter prints excerpts of these scripts; the files here are the full versions. Each script's docstring names the command that runs it.

Output was captured on a GeForce GTX 1650 (sm_75, compute capability 7.5) with PyTorch 2.14.1 built for CUDA 13.0, Triton 3.8.0, and driver 580. That GPU has no Tensor Cores, so kernel names and timings on your hardware will differ. Read the captured output for its structure, not its numbers.

Unless the table says otherwise, a script needs Python 3.10 or newer, an NVIDIA GPU, and PyTorch 2.x with CUDA support (which bundles Triton, TorchDynamo, TorchInductor, and NCCL). Run the commands from inside `code/`.

### Following one line of PyTorch down to the GPU

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `kernel_choice.py` | Changing a dimension, the data type, or the layout makes cuBLAS pick a different kernel | `python kernel_choice.py` | Base setup |

### Working with the CUDA runtime

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `cpu_gpu_timing.py` | `time.time()` alone measures the enqueue; synchronization and CUDA events measure the work | `python cpu_gpu_timing.py` | Base setup |
| `memory_questions.py` | Live tensors, reserved memory, peak, and allocator retries across an allocation, a free, and a failed request | `python memory_questions.py` | Base setup |
| `cuda_graph_dump.py` | Captures a small CUDA graph, writes it as DOT (`outputs/cuda_graph.dot`), and prints its edges | `python cuda_graph_dump.py` | Base setup plus the `cuda.bindings` package |
| `cuda_graph_demo.py` | Eager launches against CUDA Graph replay for 150 small kernels and for one large matrix multiplication | `python cuda_graph_demo.py` | Base setup |

### Understanding the compiler stack

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `compile_demo.py` | The FX graph TorchDynamo captures, the guards it records, and the Triton kernel TorchInductor generates | `python compile_demo.py` (all three stages). Single stages are listed in the docstring, for example `TORCH_LOGS=guards python compile_demo.py --run inductor` | Base setup |
| `graph_break_demo.py` | A data-dependent `if` splits the graph; `torch.where` keeps it whole | `python graph_break_demo.py`, or `TORCH_LOGS=graph_breaks python graph_break_demo.py` to see the break reported | Base setup |
| `slow_kernel_demo.py` | Cases where compiling does not help, judged by achieved memory bandwidth against the GPU's peak | `python slow_kernel_demo.py` | Base setup |
| `recompile_demo.py` | Compilation counts for batch sizes 1 to 8 under four shape strategies | `python recompile_demo.py`, or `TORCH_LOGS=recompiles python recompile_demo.py` for the reasons | Base setup |
| `triton_vector_add.py` | A first Triton kernel: vector add, checked against PyTorch, with the generated IR and PTX | `python triton_vector_add.py` | Base setup |
| `triton_fused_softmax.py` | A row softmax fused into one Triton kernel | `python triton_fused_softmax.py` | Base setup |
| `triton_matmul.py` | A tiled FP16 matrix multiplication with a loop over K and a small autotuner | `python triton_matmul.py` | Base setup |
| `xla_demo.py` | The same function through JAX: StableHLO before optimization and the fused HLO after | `python xla_demo.py` | JAX. The CPU build is enough; no GPU or PyTorch needed |

### Using the optimized libraries

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `cublaslt_log.py` | Which cuBLASLt calls PyTorch makes, read from the library's own log | `CUBLASLT_LOG_LEVEL=5 python cublaslt_log.py 4096` and again with `64` (also saved as `commands/cublaslt_log_two_batch_sizes.sh`) | Base setup. The variable must be set before the process starts |
| `cudnn_fusion.py` | Convolution, bias, and ReLU as one cuDNN graph API plan against three separate PyTorch kernels | `PYTHONPATH=<dir with nvidia-cudnn-frontend> python cudnn_fusion.py` | Base setup plus `nvidia-cudnn-frontend` |
| `sdpa_backends.py` | Forces each `scaled_dot_product_attention` backend and records time and extra peak memory | `python sdpa_backends.py` | Base setup. The FlashAttention and cuDNN attention backends need compute capability 8.0 or newer |

### Moving data between GPUs with NCCL and RCCL

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `nccl_log.py` | One all-reduce with NCCL debug logging, to practice reading the start-up log and forcing an algorithm | `NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING,ENV python nccl_log.py 1` (the script turns on `NCCL_DEBUG=INFO` if it is not set). For two ranks and a forced algorithm see the docstring, for example `python nccl_log.py 2 Ring` | Base setup. Two ranks on one GPU is unsupported by NCCL in production; the script sets `NCCL_MULTI_RANK_GPU_ENABLE=1` so the demonstration can run |
| `commands/nccl_tests_all_reduce_sweep.sh` | The single-node all-reduce sweep command over message sizes on eight GPUs | Fragment, cannot run from this repository. Run the command from a built nccl-tests checkout | The nccl-tests project built on a multi-GPU host. The chapter prints no output for it |

### Managing version compatibility across the stack

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `compat_inventory.py` | Prints PyTorch, CUDA runtime, cuDNN, NCCL, and driver versions, the device, and the compiled architectures as JSON | `python compat_inventory.py` | Base setup |
| `pin_validated_set.sh` | Writes a constraints file from a validated environment, sets the extension architecture list, and emits a Dockerfile fragment with a build-time version assertion | `bash pin_validated_set.sh` inside the validated virtual environment. It writes `constraints.txt` and `Dockerfile.snippet` to the current folder | bash and pip. The Dockerfile fragment contains a digest placeholder you must resolve yourself |

### Profiling from the outside in

| File | What it shows | How to run it | Requirements |
|---|---|---|---|
| `workload_config.py` | A workload configuration saved as JSON next to a step time measured after warm-up | `python workload_config.py` | Base setup |
| `internal_profiler.py` | `torch.profiler` on a small FP16 model with labelled phases and an NVTX range; exports a Chrome trace | `python internal_profiler.py`. It overwrites `outputs/trace.json`, which you can open at https://ui.perfetto.dev | Base setup |
| `commands/nsys_profile_timeline.sh` | The Nsight Systems command for a system timeline | Fragment, cannot run as is. `train.py` stands for your own training entry point | Nsight Systems. The chapter prints no output for it |
| `commands/ncu_profile_kernel.sh` | The Nsight Compute command for per-kernel metrics with a Roofline section | Fragment, cannot run as is. `workload.py` stands for your own script | Nsight Compute. The chapter prints no output for it |

### Captured output

Each `outputs/<script>.txt` holds the output of the script with the same name. Three more files sit next to them: `outputs/cuda_graph.dot` (written by `cuda_graph_dump.py`), `outputs/trace.json` (written by `internal_profiler.py`; the chapter's profiled-step timeline figure is drawn from it), and `outputs/pin_validated_set.txt` (the constraints the shell script produced).

`code/README.md` is the short index that ships with the scripts. The files in `code/commands/` are the shell commands the chapter prints that are not scripts of their own.

## Study worksheet

Work through [WORKSHEET.md](WORKSHEET.md) for learning objectives, key terms, questions, worked exercises, a hands-on lab, and answers.
