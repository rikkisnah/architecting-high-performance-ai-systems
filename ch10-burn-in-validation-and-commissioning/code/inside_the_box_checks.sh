# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Checking the fabric with RDMA and NCCL tests (Knowing which path you are testing)
# Measures the scale-up path inside one node and proves the run did not use the
# network. A collection of commands. Needs a built nvbandwidth in the current
# directory, nccl-tests built under ./build, MPI (mpirun), and nvidia-smi.

# Inside the box: copy bandwidth over every GPU pair
./nvbandwidth -t device_to_device_memcpy_write_ce

# NVLink state and error counters (take a before and an after)
nvidia-smi nvlink -s
nvidia-smi nvlink -e

# Single-node all-reduce sweep with correctness checking
mpirun -np 8 ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1 -c 1

# Prove it stayed inside the box: forbid the network transport and read what NCCL chose
NCCL_DEBUG=INFO NCCL_NET_DISABLE=1 mpirun -np 8 ./build/all_reduce_perf -b 1G -e 1G -n 200 -c 1 -g 1 2>&1 | grep -E "via P2P|via NET|NVLS|Connected all rings"

# ...and confirm the NIC counters did not move while it ran
for d in /sys/class/infiniband/*/ports/1/counters; do echo "$d"; cat "$d"/port_xmit_data; done
