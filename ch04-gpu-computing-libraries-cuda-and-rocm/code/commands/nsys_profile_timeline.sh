# Chapter 4, GPU Computing Libraries: CUDA and ROCm
# Section: Profiling from the outside in > Step 3: Reading the system timeline
# Listing: run a training entry point under Nsight Systems.
# Fragment: train.py is a stand-in for whatever script launches your own job and is not
# in this repository. Needs Nsight Systems. The chapter prints no output for this command.
# The command below this header is exactly as printed in the chapter.

nsys profile --trace=cuda,nvtx,osrt --sample=none -o trace python train.py
