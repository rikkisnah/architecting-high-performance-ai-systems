# Chapter 4, GPU Computing Libraries: CUDA and ROCm
# Section: Moving data between GPUs with NCCL and RCCL > Testing the communication path with nccl-tests
# Listing: single-node all-reduce sweep over message sizes on eight GPUs.
# Fragment: it needs the nccl-tests project built on a multi-GPU host and is run from
# that project's folder. nccl-tests is not part of this repository, and the chapter
# prints no output for this command.
# The command below this header is exactly as printed in the chapter.

./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8
