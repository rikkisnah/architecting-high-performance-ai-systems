# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Checking every node (DCGM on NVIDIA: Reading the driver's error log)
# Finds which GPU logged an Xid, then checks ECC counters and row remapping.
# Needs nvidia-smi and rights to read the kernel log.

# Which GPU? The line before the Xid names the bus id
dmesg -T | grep -B1 -i xid | grep -E "GPU at|Xid"

# Memory errors and row remapping, compared with the pre-run snapshot
nvidia-smi -q -d ECC
nvidia-smi --query-remapped-rows=gpu_uuid,remapped_rows.correctable,remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure --format=csv
