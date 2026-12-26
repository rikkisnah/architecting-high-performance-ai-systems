#!/bin/bash
# Chapter 11A, "Cluster Orchestration with Slurm and Kubernetes"
# Section: "Slurm for GPU clusters" > "Keeping bad nodes out of the queue"
# /etc/slurm/prolog.d/10-gpu-health.sh (also linked in epilog.d)
set -o pipefail
node=$SLURMD_NODENAME
fail() { logger -t gpu-health "$node: $1"; exit 1; }

expected=8
if [[ $node == mi300x-* ]]; then
  rows=$(amd-smi metric --ecc --json |
    jq -r '.[] | "\(.gpu),\(.ecc.total_uncorrectable_count)"') ||
    fail "AMD ECC query failed"
else
  [[ $node == nvl-* ]] && expected=4
  field=ecc.errors.uncorrected.volatile.total
  rows=$(nvidia-smi --query-gpu=index,"$field" \
    --format=csv,noheader,nounits) || fail "NVIDIA ECC query failed"
fi

[[ -n $rows ]] || fail "no GPU ECC readings returned"
seen=()
while IFS=, read -r gpu count; do
  [[ $gpu =~ ^(0|[1-9][0-9]*)$ ]] || fail "invalid GPU index: $gpu"
  (( gpu < expected )) || fail "unexpected GPU $gpu"
  [[ -z ${seen[gpu]} ]] || fail "duplicate reading for GPU $gpu"
  count=${count# }  # nvidia-smi puts a space after the comma
  [[ $count =~ ^[0-9]+$ ]] || fail "GPU $gpu: ECC reading unavailable"
  [[ $count =~ ^0+$ ]] || fail "GPU $gpu: $count uncorrectable errors"
  seen[gpu]=1
done <<< "$rows"

for ((gpu=0; gpu<expected; gpu++)); do
  [[ -n ${seen[gpu]} ]] || fail "GPU $gpu: ECC reading missing"
done
exit 0
