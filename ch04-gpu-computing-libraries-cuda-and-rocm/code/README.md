<!-- #ai-assisted with Claude (Anthropic) with human supervision -->

# Chapter 4 code

Runnable examples for Chapter 4 (GPU Computing Libraries: CUDA and ROCm). Each script has a docstring with the command to run it, and its captured output is in `outputs/`.

Output was captured on a GeForce GTX 1650 (sm_75), PyTorch 2.14.1+cu130, Triton 3.8.0. Kernel names and timings differ on other GPUs. Two scripts need extra packages: `cudnn_fusion.py` needs `nvidia-cudnn-frontend` and `xla_demo.py` needs `jax`.

| Section | Scripts |
|---|---|
| Following one line down | `kernel_choice.py` |
| CUDA runtime | `cpu_gpu_timing.py`, `memory_questions.py`, `cuda_graph_demo.py`, `cuda_graph_dump.py` |
| Compiler stack | `compile_demo.py`, `graph_break_demo.py`, `recompile_demo.py`, `slow_kernel_demo.py`, `triton_vector_add.py`, `triton_fused_softmax.py`, `triton_matmul.py`, `xla_demo.py` |
| Libraries | `cublaslt_log.py`, `cudnn_fusion.py`, `sdpa_backends.py` |
| NCCL | `nccl_log.py` |
| Versions | `compat_inventory.py`, `pin_validated_set.sh` |
| Profiling | `workload_config.py`, `internal_profiler.py` (writes `outputs/trace.json`, which Figure 4.10 is drawn from) |
