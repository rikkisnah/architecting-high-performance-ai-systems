# Chapter 12, "Observability for AI Systems at Scale"
# Section: Reading GPU errors and memory health (Xid events)
# Lists NVIDIA driver Xid events from the kernel log.
# Needs a Linux node with the NVIDIA driver, and rights to read the kernel log.

# Find Xid events, and the line before each one names the GPU
dmesg -T | grep -B1 -i "NVRM: Xid"
