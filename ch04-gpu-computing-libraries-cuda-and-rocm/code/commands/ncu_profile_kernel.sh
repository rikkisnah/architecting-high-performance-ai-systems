# Chapter 4, GPU Computing Libraries: CUDA and ROCm
# Section: Profiling from the outside in > Step 4: Profiling the critical kernel
# Listing: profile the first launch of a kernel with Nsight Compute, Roofline section included.
# Fragment: workload.py is a placeholder for your own script and is not in this
# repository. Needs Nsight Compute. The chapter prints no output for this command.
# The command below this header is exactly as printed in the chapter.

ncu --set roofline --launch-count 1 -o kernel python workload.py
