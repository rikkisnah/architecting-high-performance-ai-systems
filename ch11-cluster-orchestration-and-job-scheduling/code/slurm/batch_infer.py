# Chapter 11B, "Job Scheduling: Placement, Fair Share, and Preemption"
# Section: "Sharing the cluster" > "Preempting without losing work"
# Note: Not runnable as is: generate stands in for the model call and is not defined in the listing.

# batch_infer.py: run with --account=batch-infer --qos=scavenger
#                 --partition=infer --requeue
import os, signal, sys

IN, OUT = "/lustre/synth/in", "/lustre/synth/out"
stop = False

def on_sigterm(signum, frame):
    global stop
    stop = True                     # finish this shard, then exit

signal.signal(signal.SIGTERM, on_sigterm)

for shard in sorted(os.listdir(IN)):
    out = os.path.join(OUT, shard)
    if os.path.exists(out):
        continue                    # finished before a preemption
    tmp = out + ".tmp"
    generate(os.path.join(IN, shard), tmp)
    os.replace(tmp, out)            # appears only when complete
    if stop:
        sys.exit(0)                 # Slurm requeues the job
