"""Add or update a SuperLink connection in the Flower config file.

In Flower 1.45 the `flwr` CLI reads the address of the SuperLink it talks to
from ~/.flwr/config.toml (or $FLWR_HOME/config.toml), not from pyproject.toml.

Usage:
    python scripts/set_connection.py NAME ADDRESS [--root-cert PATH]

Examples:
    python scripts/set_connection.py lab 192.168.1.10:8000          # insecure (lab LAN)
    python scripts/set_connection.py lab 192.168.1.10:8000 --root-cert certificates/ca.crt
"""

import argparse
import os
import subprocess
from pathlib import Path

import tomli
import tomli_w

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("name", help="connection name, used as: flwr run . NAME")
parser.add_argument("address", help="SuperLink address as HOST:PORT, e.g. 192.168.1.10:8000")
parser.add_argument("--root-cert", help="CA certificate (PEM) to enable TLS; omit for insecure mode")
args = parser.parse_args()

config_path = Path(os.environ.get("FLWR_HOME", Path.home() / ".flwr")) / "config.toml"
if not config_path.exists():
    # Let flwr create its default file first (it contains the built-in 'local' connection)
    subprocess.run(["flwr", "config", "list"], capture_output=True, check=False)

config = tomli.loads(config_path.read_text()) if config_path.exists() else {}
connections = config.setdefault("superlink", {})

entry = {"address": args.address}
if args.root_cert:
    entry["root-certificates"] = str(Path(args.root_cert).expanduser().resolve())
else:
    entry["insecure"] = True
connections[args.name] = entry

config_path.parent.mkdir(parents=True, exist_ok=True)
config_path.write_text(tomli_w.dumps(config))
print(f"Connection '{args.name}' -> {args.address} written to {config_path}")
