# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Walking the commissioning workflow from rack to production (Commissioning workflow), Gate 3
# The ten commands that are the minimum on every new NVIDIA node. Needs
# nvidia-smi, DCGM (dcgmi), a built nvbandwidth in the current directory, ibstat,
# mlxlink, nccl-tests built under ./build, and MPI (mpirun). Command 6 writes
# diag.json into the current directory.

nvidia-smi -L                                                     # 1. count and identity
nvidia-smi --query-gpu=name,serial,driver_version,vbios_version,pcie.link.gen.current,pcie.link.width.current --format=csv   # 2. golden settings
nvidia-smi nvlink -s                                              # 3. every link active
nvidia-smi -q -d ECC                                              # 4. baseline memory errors
dmesg -T | grep -i xid                                            # 5. anything already logged
dcgmi diag -r 3 --fail-early -j > diag.json                       # 6. readiness under load
./nvbandwidth -t device_to_device_memcpy_write_ce                 # 7. inside the box
ibstat | grep -E "State|Rate|Physical"                            # 8. every NIC up at rate
mlxlink -d mlx5_0 -m -c -e                                        # 9. physical layer clean
mpirun -np 8 ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1 -c 1    # 10. correct and fast
