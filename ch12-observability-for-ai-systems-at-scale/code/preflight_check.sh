#!/bin/bash
#ai-assisted with OCA/OpenAI Model with human supervision
# preflight_check.sh: a pre-job health check that returns a decision.
# It prints one line of JSON and exits 0 (admit, or admit with warning) or
# 1 (quarantine). Run it from the Slurm prolog: a non-zero exit drains the
# node and sends the job back to the queue (see Chapter 11A).
set -euo pipefail

ASSET_TABLE="${ASSET_TABLE:-/etc/cluster/asset-table.csv}"
CLEAN_SINCE="${CLEAN_SINCE:--30 min}"   # when the node was last known clean
NODE="$(hostname -s)"
reasons=()
warnings=()

check_gpu_count() {
  local expected found
  expected=$(grep -c "^${NODE}," "$ASSET_TABLE" || true)
  found=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)
  [ "$found" -eq "$expected" ] || reasons+=("gpu_count ${found} of ${expected}")
}

check_memory_repair() {
  local uuid pending failure
  while IFS=', ' read -r uuid pending failure; do
    [ "$failure" = "0" ] || reasons+=("remap_failure ${uuid}")
    [ "$pending" = "0" ] || warnings+=("remap_pending ${uuid}")
  done < <(nvidia-smi --query-remapped-rows=gpu_uuid,remapped_rows.pending,remapped_rows.failure --format=csv,noheader)
}

check_recent_xids() {
  local xids
  xids=$(journalctl -k --since "$CLEAN_SINCE" | grep -o "NVRM: Xid ([^)]*): [0-9]*" | awk '{print $NF}' | sort -un | paste -sd' ' - || true)
  [ -z "$xids" ] || reasons+=("xid ${xids} since last clean state")
}

check_quick_diagnostic() {
  dcgmi diag -r 1 > /dev/null 2>&1 || reasons+=("dcgmi diag -r 1 failed")
}

json_list() {
  # Print the arguments as a JSON list of strings.
  local out="" item
  for item in "$@"; do out+="\"${item}\", "; done
  echo "[${out%, }]"
}

print_decision() {
  local decision="admit"
  [ "${#warnings[@]}" -eq 0 ] || decision="admit_with_warning"
  [ "${#reasons[@]}" -eq 0 ] || decision="quarantine"
  echo "{\"node\": \"${NODE}\", \"check\": \"preflight\", \"decision\": \"${decision}\", \"reasons\": $(json_list ${reasons[@]+"${reasons[@]}"}), \"warnings\": $(json_list ${warnings[@]+"${warnings[@]}"})}"
  [ "$decision" != "quarantine" ]
}

check_gpu_count
check_memory_repair
check_recent_xids
check_quick_diagnostic
print_decision
