# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Checking every node (RVS and AGFHC on AMD)
# Idle sanity read, GPU stress, and error readings on an AMD Instinct node. Run
# the last three commands before and after the stress run and compare. Needs
# amd-smi and the ROCm Validation Suite (rvs). The configuration path is the
# MI300X one from the chapter: use the one that matches your GPU.

# Idle sanity: utilization near zero, temperature well under the limit
amd-smi monitor -putm

# GPU stress with the MI300X-specific configuration
rvs -c /opt/rocm/share/rocm-validation-suite/conf/MI300X/gst_single.conf

# Memory errors, retired pages, and platform error records
amd-smi metric -e
amd-smi bad-pages
amd-smi ras --cper
