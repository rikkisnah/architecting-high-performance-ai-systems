# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Checking every node (DCGM on NVIDIA)
# The dcgmi diag invocations that matter for burn-in, plus a plain compute stress.
# A collection of commands: pick the one you need. Needs DCGM (dcgmi) on a node
# with NVIDIA GPUs, and a built copy of gpu_burn in the current directory for the
# last command.

# Level 3: stop at the first failure, write JSON you can keep
dcgmi diag -r 3 --fail-early -j > node01_diag.json

# Retest only GPUs 0 and 1 after a repair
dcgmi diag -r 3 -i 0,1 -j

# Hold the stress phase longer (seconds) when you want more heat
dcgmi diag -r 3 -p diagnostic.test_duration=600 -j

# Plain compute stress for ten minutes
./gpu_burn 600
