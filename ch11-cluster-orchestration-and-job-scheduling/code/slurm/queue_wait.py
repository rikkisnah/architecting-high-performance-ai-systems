#!/usr/bin/env python3
# Chapter 11, "Cluster Orchestration and Job Scheduling"
# Section: "Sharing the cluster: quotas, fair share, and preemption" > "Measuring whether the policy works"
"""Queue wait by kind of work (account) and job size.

sacct -a -X -n -P -S now-7days -E now \
      --format=Account,AllocTRES,Submit,Start | ./queue_wait.py
"""
import sys
from datetime import datetime

BUCKETS = [(1, 8, "1-8"), (9, 64, "9-64"), (65, 256, "65-256"),
           (257, 10**9, "257+")]

def gpus(tres):
    for item in tres.split(","):
        key, _, val = item.partition("=")
        if key == "gres/gpu":
            return int(val)
    return 0

waits = {}
for line in sys.stdin:
    acct, tres, submit, start = line.rstrip("\n").split("|")
    n = gpus(tres)
    if n == 0 or start in ("", "None", "Unknown"):
        continue                    # CPU-only, or never started
    iso = datetime.fromisoformat
    hours = (iso(start) - iso(submit)).total_seconds() / 3600
    b = next(i for i, (lo, hi, _) in enumerate(BUCKETS)
             if lo <= n <= hi)
    waits.setdefault((acct, b), []).append(hours)

print(f"{'account':<12} {'GPUs':>7} {'jobs':>5}"
      f" {'p50 h':>6} {'p90 h':>6}")
for (acct, b), w in sorted(waits.items()):
    w.sort()
    p50 = w[len(w) // 2]
    p90 = w[min(len(w) - 1, int(len(w) * 0.9))]
    print(f"{acct:<12} {BUCKETS[b][2]:>7} {len(w):>5}"
          f" {p50:>6.1f} {p90:>6.1f}")
