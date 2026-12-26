# Chapter 6B, "AI Fabric Technologies and Diagnostics"
# Section: "Validating and diagnosing the fabric" > "Validating from the bottom up" > "Rung 2: RDMA between pairs"
# Note: two commands for two different machines, not one script. Run the first on
# the receiving server, then the second on the sending server. <receiver> is the
# chapter's placeholder for the receiver's address.
# Platform: AMD ROCm (--use_rocm=0 selects ROCm device 0 on each server).

# receiving server
ib_write_bw -d mlx5_0 --use_rocm=0 --report_gbits

# sending server
ib_write_bw -d mlx5_0 --use_rocm=0 --report_gbits <receiver>
