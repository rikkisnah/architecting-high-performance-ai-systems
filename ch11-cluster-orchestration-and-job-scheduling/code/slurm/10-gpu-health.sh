#!/bin/bash
# Chapter 11, "Cluster Orchestration and Job Scheduling"
# Section: "Slurm for GPU clusters" > "Keeping bad nodes out of the queue"
# /etc/slurm/prolog.d/10-gpu-health.sh (also linked in epilog.d)
# Runs as root on each node of a job. Exit 1 drains the node.
fail() { logger -t gpu-health "$SLURMD_NODENAME: $1"; exit 1; }

nvidia_check() {
  found=$(nvidia-smi -L | grep -c '^GPU')
  ecc=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total \
        --format=csv,noheader,nounits | awk '{s += $1} END {print s+0}')
}
amd_check() {
  found=$(amd-smi list | grep -c '^GPU:')
  ecc=$(amd-smi metric --ecc | \
        awk '/TOTAL_UNCORRECTABLE_COUNT/ {s += $2} END {print s+0}')
}

case "$SLURMD_NODENAME" in
  mi300x-*) expected=8; amd_check ;;
  nvl-*)    expected=4; nvidia_check ;;
  *)        expected=8; nvidia_check ;;
esac

[ "$found" -eq "$expected" ] || fail "found $found of $expected GPUs"
[ "$ecc" -eq 0 ] || fail "$ecc uncorrectable ECC errors"
exit 0
