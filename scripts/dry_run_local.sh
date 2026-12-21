#!/usr/bin/env bash
# STEP 1: rehearse the REAL deployment on one machine.
# Starts a real SuperLink and N real SuperNodes (separate processes talking over
# the network stack via 127.0.0.1), exactly as on separate devices.
#
#   Usage: scripts/dry_run_local.sh start [N]    # default N = 2
#          scripts/dry_run_local.sh stop
#
# After "start", launch a run from another terminal:
#   flwr run . localhost --stream
# Logs are in logs/, process ids in logs/dry_run.pids.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PIDS=logs/dry_run.pids

case "${1:-}" in
  start)
    N="${2:-2}"
    [ -f "${PIDS}" ] && { echo "Already running (see ${PIDS}). Run '$0 stop' first."; exit 1; }
    scripts/start_server.sh 8000 > logs/superlink.log 2>&1 &
    echo $! >> "${PIDS}"
    sleep 4
    for ((i = 0; i < N; i++)); do
        # every SuperNode on the same machine needs its own local port (9094, 9095, ...)
        scripts/start_client.sh 127.0.0.1 "${i}" "${N}" $((9094 + i)) > "logs/supernode_${i}.log" 2>&1 &
        echo $! >> "${PIDS}"
    done
    python scripts/set_connection.py localhost 127.0.0.1:8000
    echo "SuperLink + ${N} SuperNodes running. Now run:  flwr run . localhost --stream"
    ;;
  stop)
    [ -f "${PIDS}" ] || { echo "Nothing to stop."; exit 0; }
    # stop SuperNodes first, then the SuperLink
    tac "${PIDS}" | while read -r pid; do kill "${pid}" 2>/dev/null || true; done
    rm -f "${PIDS}"
    echo "Stopped."
    ;;
  *)
    sed -n '2,12p' "$0"; exit 1
    ;;
esac
