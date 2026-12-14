# Chapter 10, "Burn-in, Validation, and Commissioning"
# Section: Checking every node (DCGM on NVIDIA: Watching while it runs)
# Prints one line per GPU every five seconds during stress: temperature, clock,
# power, and the active throttle reasons. Needs nvidia-smi. Stop it with Ctrl-C.

# Every GPU should sit near rated power at a stable clock; watch for throttle reasons
nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm,power.draw,clocks_event_reasons.active --format=csv -l 5
