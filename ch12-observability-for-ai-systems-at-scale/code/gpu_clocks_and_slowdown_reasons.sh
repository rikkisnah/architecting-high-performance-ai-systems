# Chapter 12, "Observability for AI Systems at Scale"
# Section: Following a symptom down to its cause (Move 2: ask which resource changed)
# Shows clocks, temperature, and power for every GPU on a node, then the reasons
# the GPU gave for slowing down.
# Needs a node with NVIDIA GPUs and the NVIDIA driver (nvidia-smi).

# Current clocks, temperature, and power for every GPU on the node
nvidia-smi --query-gpu=index,uuid,clocks.sm,temperature.gpu,power.draw --format=csv

# The reasons the GPU gave for slowing down (software cap, power, thermal)
nvidia-smi -q -d PERFORMANCE
