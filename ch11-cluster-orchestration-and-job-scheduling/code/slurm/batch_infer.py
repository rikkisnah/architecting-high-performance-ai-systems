# Chapter 11, "Cluster Orchestration and Job Scheduling"
# Section: "Sharing the cluster: quotas, fair share, and preemption" > "Preempting without losing work"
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
    done = os.path.join(OUT, shard + ".done")
    if os.path.exists(done):
        continue                    # finished before a preemption
    generate(os.path.join(IN, shard), os.path.join(OUT, shard))
    open(done, "w").close()
    if stop:
        sys.exit(0)                 # Slurm requeues the job
