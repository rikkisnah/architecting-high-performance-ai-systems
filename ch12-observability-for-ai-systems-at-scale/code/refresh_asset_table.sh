#!/bin/bash
#ai-assisted with OCA/OpenAI Model with human supervision
# refresh_asset_table.sh: print this node's rows of the asset table.
# Run at boot and whenever the node returns from repair, and store the output
# in the fleet's asset table. The GPU columns come from nvidia-smi. The NIC,
# switch port, rack, and install date come from the inventory file, which has
# one line per GPU: node,gpu_index,nic,switch_port,rack,installed
set -euo pipefail

INVENTORY="${1:-/etc/cluster/inventory.csv}"
NODE="$(hostname -s)"

inventory_columns() {
  # Print nic,switch_port,rack,installed for one GPU index of this node.
  awk -F, -v node="$NODE" -v gpu="$1" \
    '$1 == node && $2 == gpu { print $3 "," $4 "," $5 "," $6; found = 1 }
     END { if (!found) exit 1 }' "$INVENTORY"
}

nvidia-smi --query-gpu=index,uuid,pci.bus_id,serial,vbios_version --format=csv,noheader |
while IFS=, read -r index uuid pci serial vbios; do
  index="${index// /}"
  if ! location="$(inventory_columns "$index")"; then
    echo "no inventory entry for ${NODE} GPU ${index}" >&2
    exit 1
  fi
  echo "${NODE},${index},${uuid// /},${pci// /},${serial// /},${vbios// /},${location}"
done
