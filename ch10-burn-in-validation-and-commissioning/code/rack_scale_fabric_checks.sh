# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Checking the fabric with RDMA and NCCL tests (Verifying a rack-scale fabric)
# Verifies the NVLink fabric and the IMEX domain on a rack-scale NVIDIA system
# (GB200 or GB300 NVL72). A collection of commands that run in different places:
# the nvidia-smi and IMEX commands on the compute hosts, the nv show commands on
# the leader NVSwitch tray, and the nvidia-fabricmanager check only on HGX hosts
# with in-chassis NVSwitches.

# Every tray must report a completed fabric with the same ClusterUUID and CliqueId
nvidia-smi -q | grep -A 4 '^    Fabric'      # State: Completed, Status: Success
nvidia-smi topo -p2p n                        # expect OK for every GPU pair
nv show cluster apps        # on the leader NVSwitch tray: NMX-C and NMX-T both up
nv show sdn partition       # the NVLink partitions match how you think the rack is cut
# NMX-T is the metrics source; NMX-C is the health check. On HGX hosts, not NVL72 nodes:
systemctl status nvidia-fabricmanager          # HGX in-chassis NVSwitch only

# IMEX: the local daemon answers, and the whole domain is connected
systemctl status nvidia-imex
nvidia-imex-ctl -q
nvidia-imex-ctl -N                            # whole domain; needs nodes_config.cfg on this node
grep -E "successfully subscribed|TRANSIENT_FAILURE|Not all clients connected" /var/log/nvidia-imex.log
