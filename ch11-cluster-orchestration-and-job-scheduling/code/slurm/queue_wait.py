#!/usr/bin/env python3
# Chapter 11B, "Job Scheduling: Placement, Fair Share, and Preemption"
# Section: "Measuring and debugging the queue" > "Measuring whether the policy works"
# Note: The chapter prints this script in five parts. This is the complete file.
"""Run ./queue_wait.py from a Slurm login node."""
import os
import subprocess
from collections import defaultdict
from math import ceil
from statistics import median
from time import time

BANDS = ((8, "1-8"), (64, "9-64"), (256, "65-256"),
         (float("inf"), "257+"))

def rows(*command):
    env = dict(os.environ, SLURM_TIME_FORMAT="%s", TZ="UTC")
    output = subprocess.check_output(command, text=True, env=env)
    for line in output.splitlines():
        yield [field.strip() for field in line.split("|")]

def gpu_band(tres):
    typed = 0
    for item in tres.split(","):
        key, _, value = item.partition("=")
        if key == "gres/gpu":
            count = int(value)
            break
        if key.startswith("gres/gpu:"):
            typed += int(value)
    else:
        count = typed
    if count:
        return next(label for limit, label in BANDS if count <= limit)

waits = defaultdict(list)
end = int(time())
week_ago = end - 7 * 86400
for acct, tres, submit, start in rows(
        "sacct", "-aXnP", "-S", "now-7days", "-E", "now",
        "--format=Account,AllocTRES,Submit,Start"):
    band = gpu_band(tres)
    if band and submit.isdigit() and start.isdigit():
        submitted, began = int(submit), int(start)
        if 0 < submitted <= began and week_ago <= began <= end:
            waits[acct, band].append((began - submitted) / 3600)

pending = defaultdict(list)
fields = ("Account:0|,tres-alloc:0|,EligibleTime:0|,"
          "PriorityLong:0|,Reason:0")
blocked = {"Dependency", "DependencyNeverSatisfied", "BeginTime",
           "JobHeldAdmin", "JobHeldUser"}
for acct, tres, eligible, priority, reason in rows(
        "squeue", "-a", "-h", "--array", "-t", "PENDING", "-O", fields):
    band = gpu_band(tres)
    if band and priority != "0" and reason not in blocked:
        if eligible.isdigit() and 0 < int(eligible) <= time():
            pending[acct, band].append(int(eligible))

now = time()
print("account GPUs started p50_h p90_h pending oldest_eligible_h")
accounts = {acct for acct, band in waits.keys() | pending.keys()}
for acct in sorted(accounts):
    for _, band in BANDS:
        started = sorted(waits.get((acct, band), []))
        queued = pending.get((acct, band), [])
        if not (started or queued):
            continue
        p50 = p90 = "-"
        if started:
            p50 = f"{median(started):.1f}"
            p90 = f"{started[ceil(0.9 * len(started)) - 1]:.1f}"
        age = f"{(now - min(queued)) / 3600:.1f}" if queued else "-"
        print(acct, band, len(started), p50, p90, len(queued), age)
