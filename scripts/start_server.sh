#!/usr/bin/env bash
# Start the SuperLink on the SERVER machine.
#
#   Usage: scripts/start_server.sh [PORT]        (default port 8000)
#
# In Flower 1.45 the SuperLink serves everything (SuperNode traffic, the flwr
# CLI and the ServerApp) over ONE HTTP port. --host 0.0.0.0 makes it reachable
# from other machines; the default (127.0.0.1) would only accept local connections.
# Keep this terminal open. Results of each run are written to ./outputs/.
set -euo pipefail
cd "$(dirname "$0")/.."          # run from the project root so outputs/ lands here
PORT="${1:-8000}"

echo "Starting SuperLink on 0.0.0.0:${PORT} (insecure mode, for a trusted lab LAN only)"
exec flower-superlink \
    --insecure \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --disable-runtime-dependency-installation
