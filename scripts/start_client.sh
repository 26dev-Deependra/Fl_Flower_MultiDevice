#!/usr/bin/env bash
# Start a SuperNode on a CLIENT device (laptop, workstation, Raspberry Pi, Jetson ...).
#
#   Usage: scripts/start_client.sh SERVER_IP PARTITION_ID NUM_PARTITIONS [LOCAL_PORT]
#
#   SERVER_IP       IP address of the server machine (add :PORT if not 8000)
#   PARTITION_ID    0, 1, 2, ... -- a different number on every device
#   NUM_PARTITIONS  total number of devices taking part
#   LOCAL_PORT      only needed when you start several SuperNodes on the SAME
#                   machine: give each one a different value (default 9094)
#
# Example (device number 2 of 4, server at 192.168.1.10):
#   scripts/start_client.sh 192.168.1.10 2 4
set -euo pipefail
if [ "$#" -lt 3 ]; then
    sed -n '2,15p' "$0"; exit 1
fi
SERVER="$1"; PARTITION_ID="$2"; NUM_PARTITIONS="$3"; LOCAL_PORT="${4:-9094}"
[[ "${SERVER}" == *:* ]] || SERVER="${SERVER}:8000"

echo "SuperNode: partition ${PARTITION_ID} of ${NUM_PARTITIONS}, connecting to ${SERVER}"
exec flower-supernode \
    --insecure \
    --superlink "${SERVER}" \
    --node-config "partition-id=${PARTITION_ID} num-partitions=${NUM_PARTITIONS}" \
    --port "${LOCAL_PORT}"
