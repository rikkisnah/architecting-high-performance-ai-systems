# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Checking the fabric with RDMA and NCCL tests (Measuring pairs, then groups, then everything)
# Pairwise RDMA bandwidth with perftest, then a two-node all-reduce. Not a script
# to run top to bottom: the first ib_write_bw line runs on the server node and
# the following ones on the client node. Addresses, device names, and host names
# are examples. Needs perftest (ib_write_bw), nccl-tests built under ./build, and
# MPI (mpirun).

# Pairwise RDMA bandwidth, same options on both ends
ib_write_bw -d mlx5_0 -x 3 -s 65536 -D 60 -q 16 --report_gbits            # server
ib_write_bw -d mlx5_0 -x 3 -s 65536 -D 60 -q 16 --report_gbits 10.0.0.2   # client

# The same test from GPU memory (GPUDirect RDMA); pick the GPU nearest the NIC
ib_write_bw -d mlx5_0 -x 3 -s 65536 -D 60 -q 16 --report_gbits --use_cuda=0 10.0.0.2

# Two-node all-reduce, one large size held for many iterations
mpirun -np 16 -N 8 -H node01,node02 ./build/all_reduce_perf -b 1G -e 1G -n 10000 -c 1 -g 1
