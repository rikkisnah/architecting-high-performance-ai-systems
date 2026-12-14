# Chapter 7, "Storage and Data Pipeline Architecture"
# Section: Bringing data closer with local NVMe, NVMe-oF, and GPUDirect Storage
#          (NVMe over Fabrics)
# Client side of NVMe-oF over RDMA: discover a target, then connect to it.
# Needs the nvme tool from the nvme-cli package, root rights, and an RDMA-capable
# path to a storage target. The address and the qualified name are examples.

# Ask a storage target which subsystems it offers (example address)
sudo nvme discover -t rdma -a 10.0.1.20 -s 4420

# Connect to one by its NVMe qualified name
sudo nvme connect -t rdma -a 10.0.1.20 -s 4420 -n nqn.2026-11.example:cache01
