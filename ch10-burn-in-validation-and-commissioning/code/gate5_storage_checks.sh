# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Walking the commissioning workflow from rack to production (Commissioning workflow), Gate 5
# Front-end throughput and a checkpoint-shaped write and read back. Run from a
# GPU node, not a login node. Needs iperf3 and fio. storage01 and /mnt/ckpt are
# example names: use your own storage target and checkpoint mount.

# TCP throughput from a GPU node to the storage or front-end target
iperf3 -c storage01 -P 8 -t 30

# Checkpoint-shaped write, then the read back, because a restore is a read
fio --name=ckpt --directory=/mnt/ckpt --rw=write --bs=1M --size=10G --numjobs=8 --direct=1 --group_reporting
fio --name=restore --directory=/mnt/ckpt --rw=read --bs=1M --size=10G --numjobs=8 --direct=1 --group_reporting
