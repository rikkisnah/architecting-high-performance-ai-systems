# Chapter 12, "Observability for AI Systems at Scale"
# Section: Letting health checks run themselves
#          (Gate the job before, during, and after)
# Captures the artifacts a pre-job gate should keep. The chapter calls this a
# sketch, not a framework: a real gate parses structured output, ties it to the
# GPU UUID, and returns a decision that changes the node's state in the scheduler.
# Needs a node with NVIDIA GPUs, nvidia-smi, DCGM (dcgmi), and journalctl.
# It writes four preflight-*.txt files into the current directory.

# Capture identity and state
nvidia-smi -q > preflight-nvidia-smi.txt
nvidia-smi topo -m > preflight-topology.txt

# Short deployment diagnostic
dcgmi diag -r 1 > preflight-dcgm.txt

# Driver events from the last half hour
journalctl -k --since "-30 min" | grep -i "NVRM: Xid" > preflight-xid.txt || true
