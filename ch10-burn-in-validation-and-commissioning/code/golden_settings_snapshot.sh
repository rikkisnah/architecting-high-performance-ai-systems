# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Planning a burn-in campaign (Freezing the configuration first)
# Commands that record what a node is, for the golden settings check, on NVIDIA
# and on AMD. A collection of commands, not a script to run top to bottom: use the
# half that matches your GPU vendor. Needs nvidia-smi and ibstat, or amd-smi and
# rocm-smi.

# Golden settings snapshot, NVIDIA
nvidia-smi --query-gpu=name,serial,driver_version,vbios_version,pcie.link.gen.current,pcie.link.width.current --format=csv
nvidia-smi nvlink -s
nvidia-smi topo -m          # the GPU, NIC, and NUMA map you expect for this server type
ibstat | grep -E "CA '|State|Rate|Physical"

# Golden settings snapshot, AMD
amd-smi list
amd-smi static -b -d
amd-smi xgmi
rocm-smi --showtopo     # older tool, still common; amd-smi is the current one
