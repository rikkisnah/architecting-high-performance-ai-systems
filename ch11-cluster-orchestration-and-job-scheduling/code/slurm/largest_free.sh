#!/bin/bash
# Chapter 11, "Cluster Orchestration and Job Scheduling"
# Section: "Sharing the cluster: quotas, fair share, and preemption" > "Measuring whether the policy works"
# largest_free.sh: idle nodes in each network domain
idle_in() {    # partition, hostlist -> idle nodes in both
  comm -12 <(sinfo -h -N -p "$1" -t idle -o %N | sort -u) \
           <(scontrol show hostnames "$2" | sort -u) | wc -l
}
printf "%-5s %-6s %5s %5s\n" pool domain nodes GPUs
while read -r part dom hosts gpn; do
  n=$(idle_in "$part" "$hosts")
  printf "%-5s %-6s %5d %5d\n" "$part" "$dom" "$n" $((n * gpn))
done <<'DOMAINS'
hgx su1   hgx-[001-032] 8
hgx su2   hgx-[033-064] 8
nvl rack1 nvl-[001-018] 4
nvl rack2 nvl-[019-036] 4
nvl rack3 nvl-[037-054] 4
nvl rack4 nvl-[055-072] 4
DOMAINS
