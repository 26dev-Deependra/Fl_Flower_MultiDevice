#!/usr/bin/env bash
# STEP 0: check that everything works on ONE machine with a short simulation.
#
#   Usage: scripts/run_local_test.sh [NUM_CLIENTS] [RUN_CONFIG]
#   e.g.   scripts/run_local_test.sh 3 "num-server-rounds=2 max-samples-per-client=2000"
#          scripts/run_local_test.sh 4 "model='resnet18' dataset='cifar10' num-server-rounds=3"
#
# It starts a SuperLink in simulation mode on 127.0.0.1:39093, registers it as
# the connection "sim", runs the app with NUM_CLIENTS simulated SuperNodes,
# streams the logs and stops the SuperLink again.
set -euo pipefail
cd "$(dirname "$0")/.."
NUM_CLIENTS="${1:-3}"
RUN_CONFIG="${2:-num-server-rounds=2 max-samples-per-client=2000}"
PORT=39093
mkdir -p logs

# Optional: give each simulated client a share of the GPU, e.g. SIM_GPUS=0.25
SIM_GPUS="${SIM_GPUS:-0}"

flower-superlink --insecure --simulation --host 127.0.0.1 --port "${PORT}" \
    --disable-runtime-dependency-installation > logs/sim_superlink.log 2>&1 &
SUPERLINK_PID=$!
trap 'kill ${SUPERLINK_PID} 2>/dev/null || true' EXIT
sleep 4

python scripts/set_connection.py sim "127.0.0.1:${PORT}"
flwr run . sim --stream \
    --federation-config "num-supernodes=${NUM_CLIENTS} client-resources-num-gpus=${SIM_GPUS}" \
    --run-config "${RUN_CONFIG}"
