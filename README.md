# Federated Learning on Multiple Real Devices with Flower

A small, readable Flower App that trains one image classifier across several
real machines on a network: one server and any number of client devices
(laptops, workstations, Raspberry Pi, Jetson). Every device trains on its own
shard of the data; only model weights travel over the network.

Tested with Flower 1.45.0, Flower Datasets 0.6.1, PyTorch 2.12, Python 3.13 on Linux.

Contents

1. What this does
2. Requirements
3. Install on every machine
4. How the `flwr` CLI finds the server (connections)
5. Step 0: test on one machine (simulation)
6. Step 1: dry run of the real deployment on one machine
7. Step 2: real multi-device training
8. Security: TLS and SuperNode authentication
9. Choosing model, dataset, strategy and non-IID data
10. Configuration reference
11. Troubleshooting
12. Project structure

---

## 1. What this does

```
                       SERVER MACHINE                                  CLIENT DEVICES
  +------------------------------------------------------+
  |  flwr run . lab   (the CLI, may also run on a laptop)|
  |        |  submits the app + run config               |
  |        v                                             |
  |  +-------------------+        port 8000 (HTTP)       |     +----------------------------+
  |  |    SuperLink      |<------------------------------------| SuperNode  partition-id=0  |
  |  |  (flower-superlink)|<-----------------------------+     |   runs ClientApp:          |
  |  +-------------------+                              |  |  |   local training on shard 0 |
  |        |  starts                                    |  |  +----------------------------+
  |        v                                            |  |  +----------------------------+
  |  +-------------------+                              |  +--| SuperNode  partition-id=1  |
  |  |    ServerApp      |  strategy (FedAvg ...),      |     +----------------------------+
  |  |  fedmd/server_app |  test-set evaluation,        |     +----------------------------+
  |  +-------------------+  writes outputs/             +-----| SuperNode  partition-id=2  |
  +------------------------------------------------------+     +----------------------------+
```

- **SuperLink** (`flower-superlink`): long-running process on the server. It
  accepts connections from SuperNodes and from the `flwr` CLI, and starts the
  ServerApp when you launch a run.
- **SuperNode** (`flower-supernode`): long-running process on each client
  device. It connects *out* to the SuperLink and runs the ClientApp whenever the
  server asks for training or evaluation.
- **ServerApp** (`fedmd/server_app.py`): your server code. Sends the global
  model, aggregates the updates with the chosen strategy, evaluates on the test
  set, saves results.
- **ClientApp** (`fedmd/client_app.py`): your client code. Loads its own data
  shard, trains locally, returns the new weights.

You never copy Python code to the devices by hand for each run: `flwr run`
packages the app (a "FAB") and the SuperLink forwards it to every SuperNode.
The devices only need the Python packages installed.

**Ports in Flower 1.45** (this changed from older releases, which used 9091/9092/9093):

| Port | Where | Purpose | Open in firewall? |
|---|---|---|---|
| 8000 (TCP) | server | single HTTP port of the SuperLink: SuperNodes, `flwr` CLI and ServerApp all use it | **yes, on the server only** |
| 9094 (TCP) | each client, 127.0.0.1 only | local port between SuperNode and its ClientApp | no |
| 39093 (TCP) | 127.0.0.1 | simulation SuperLink of `scripts/run_local_test.sh` | no |

Client devices only make outgoing connections, so they need no open ports.

## 2. Requirements

- Python **3.11 or newer** on every machine (Flower 1.45 does not support 3.10).
- All machines on the same network (or able to reach the server's port 8000).
- Internet access on each machine the first time a dataset is used (datasets are
  downloaded from the Hugging Face Hub and cached), or see `scripts/prefetch_data.py`.
- Same `flwr` version on all machines.
- Rough guide per device: CNN + MNIST runs on a Raspberry Pi 4/5 (64-bit OS);
  ResNet-18 / MobileNetV2 on CIFAR want a laptop CPU or better, ideally a GPU.

## 3. Install on every machine

Do this on the server and on every client device. Copy (or `git clone`) this
folder to each machine first; clients strictly need only the packages and
`scripts/start_client.sh`, but having the same folder everywhere is simpler.

```bash
cd flower_fl_multidevice
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

# 1) PyTorch for THIS device (pick the right command at https://pytorch.org/get-started/locally/)
pip install torch torchvision          # CPU / default CUDA build on Linux, MPS on macOS
# Jetson: install NVIDIA's JetPack PyTorch wheel instead.

# 2) Flower and Flower Datasets (pinned versions)
pip install -r requirements.txt

# 3) Check
flwr --version                          # must print 1.45.0 on every machine
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Note: `requirements.txt` installs `flwr[simulation]` (includes Ray) so that
Step 0 works. On a client-only device where Ray does not install (for example a
32-bit OS) `pip install flwr==1.45.0 "flwr-datasets[vision]==0.6.1"` is enough.

All commands below are run from the project folder with the venv activated.

## 4. How the `flwr` CLI finds the server (connections)

In Flower 1.45 the address of the SuperLink is **not** stored in
`pyproject.toml` any more. The `flwr` CLI reads named *connections* from
`~/.flwr/config.toml` (or `$FLWR_HOME/config.toml`):

```toml
[superlink.lab]
address = "192.168.1.10:8000"
insecure = true
```

and you use it as `flwr run . lab`. There is no `flwr` sub-command to add a
connection, so this project ships a small helper that edits the file for you:

```bash
python scripts/set_connection.py lab 192.168.1.10:8000
flwr config list                       # shows all connections
```

The scripts for Step 0 and Step 1 create the connections `sim` and
`localhost` automatically. A full example is in `config/flwr_config_example.toml`.

(If you add an old-style `[tool.flwr.federations]` section to `pyproject.toml`,
`flwr run` will move it into `~/.flwr/config.toml` and comment it out in
`pyproject.toml`.)

## 5. Step 0: test on one machine (simulation)

Checks the code, the packages and the dataset download, without any network
set-up. Run on any one machine (for example the server):

```bash
scripts/run_local_test.sh
```

This starts a simulation SuperLink on 127.0.0.1:39093, runs 2 rounds of
CNN + MNIST with 3 simulated clients (2000 samples each), prints the logs and
stops. Expected ending (numbers vary slightly):

```
[server] round 0: test-loss=2.3069 test-acc=0.0958
[server] round 1: test-loss=2.2772 test-acc=0.1758
[server] round 2: test-loss=2.1281 test-acc=0.3573
[server] finished in 21 s. Results saved to .../flower_fl_multidevice/outputs/20261220-124937_cnn_mnist_fedavg
```

Other settings: `scripts/run_local_test.sh NUM_CLIENTS "RUN_CONFIG"`, e.g.

```bash
scripts/run_local_test.sh 4 "model='resnet18' dataset='cifar10' num-server-rounds=3 max-samples-per-client=2000"
SIM_GPUS=0.25 scripts/run_local_test.sh 4      # let each simulated client use 1/4 of the GPU
```

In simulation the clients use the CPU unless you set `SIM_GPUS`.

## 6. Step 1: dry run of the real deployment on one machine

Same processes as the real deployment (one SuperLink, several SuperNodes),
but all on 127.0.0.1. If this works, Step 2 differs only in IP addresses.

```bash
scripts/dry_run_local.sh start 3        # SuperLink + 3 SuperNodes (partitions 0,1,2)
flwr supernode list localhost           # should show 3 nodes "online"
flwr run . localhost --stream --run-config "num-server-rounds=3 min-nodes=3"
scripts/dry_run_local.sh stop           # stop the SuperLink and the SuperNodes
```

Logs of the background processes are in `logs/` (`superlink.log`,
`supernode_0.log`, ...). Each SuperNode on the same machine needs its own local
port (9094, 9095, 9096); the script handles that.

## 7. Step 2: real multi-device training

Example: server at 192.168.1.10 and 3 client devices. Replace the IP with yours.

**7.1 Find the server IP** (on the server)

```bash
hostname -I            # Linux (first address)
ipconfig getifaddr en0 # macOS
ipconfig               # Windows, "IPv4 Address"
```

**7.2 Open port 8000 on the server**

```bash
sudo ufw allow 8000/tcp                                   # Ubuntu with ufw
sudo firewall-cmd --add-port=8000/tcp --permanent && sudo firewall-cmd --reload   # Fedora/RHEL
# Windows: allow "python" when the firewall prompt appears, or add an inbound rule for TCP 8000
```

From a client you can check reachability with `nc -zv 192.168.1.10 8000`
(or `Test-NetConnection 192.168.1.10 -Port 8000` in PowerShell).

**7.3 Start the SuperLink** (server, terminal 1, keep open)

```bash
scripts/start_server.sh
```

which runs

```bash
flower-superlink --insecure --host 0.0.0.0 --port 8000 --disable-runtime-dependency-installation
```

`--host 0.0.0.0` is essential: the default (127.0.0.1) accepts only local
connections. `--disable-runtime-dependency-installation` stops Flower from
trying to `uv sync` a fresh copy of PyTorch for every run; we installed the
packages ourselves in Section 3.

**7.4 Start one SuperNode per device** (on each client, keep open)

Give every device a different partition id, 0 .. N-1, and the same N:

```bash
# device A                                     # device B                                     # device C
scripts/start_client.sh 192.168.1.10 0 3       scripts/start_client.sh 192.168.1.10 1 3       scripts/start_client.sh 192.168.1.10 2 3
```

which runs

```bash
flower-supernode --insecure --superlink 192.168.1.10:8000 \
    --node-config "partition-id=0 num-partitions=3" --port 9094
```

A SuperNode keeps retrying until the SuperLink is reachable, so start order
does not matter. The server machine can also act as a client: just start a
SuperNode there too.

**7.5 Launch the run** (server, terminal 2; or any laptop that can reach port 8000)

```bash
python scripts/set_connection.py lab 192.168.1.10:8000      # once
flwr supernode list lab                                     # are all devices online?
flwr run . lab --stream --run-config "min-nodes=3 num-server-rounds=10"
```

Set `min-nodes` to the number of devices: each round waits until that many
are connected. Change the experiment entirely on the command line, for example:

```bash
flwr run . lab --stream --run-config "model='resnet18' dataset='cifar10' partitioning='dirichlet' dirichlet-alpha=0.3 num-server-rounds=20 min-nodes=3"
```

**7.6 Watch and manage runs**

```bash
flwr list lab                      # all runs and their status (alias: flwr ls)
flwr log <run-id> lab              # stream the logs of a run (Ctrl+C only stops watching)
flwr log <run-id> lab --show       # print the logs so far and exit
flwr stop <run-id> lab             # cancel a run
flwr supernode list lab            # connected devices
```

Without `--stream`, `flwr run` returns immediately after printing the run id.

**7.7 Results**

On the **server**, in the folder where the SuperLink was started:

```
outputs/20261220-125206_cnn_mnist_fedavg/
    final_model.pt      # state_dict of the final global model
    metrics.csv         # one row per round
    metrics.json        # same, plus the full run config and duration
```

`metrics.csv` columns: `round`, `train-loss` (average over clients),
`eval-loss` / `eval-acc` (clients' local validation split, averaged),
`test-loss` / `test-acc` (server, official test split). Round 0 is the
untrained initial model.

Load the model later:

```python
import torch
from fedmd.models import get_model
net = get_model("cnn", in_channels=1, num_classes=10)
net.load_state_dict(torch.load("outputs/<run>/final_model.pt"))
```

**7.8 Shut down**: Ctrl+C in the SuperLink and SuperNode terminals.

### Windows devices

The `.sh` scripts need bash (Git Bash or WSL). In PowerShell run the commands directly:

```powershell
flower-supernode --insecure --superlink 192.168.1.10:8000 --node-config "partition-id=1 num-partitions=3" --port 9094
```

## 8. Security: TLS and SuperNode authentication

Insecure mode sends weights unencrypted and lets any machine join. Fine for a
closed lab LAN; not for anything else. Flower 1.45 supports both of the
following (commands from `--help` of 1.45; not exercised by the scripts):

**TLS (encrypted connections)**. Create a CA and a server certificate whose
subject alternative names include the server's IP or hostname (Flower's docs
provide a `generate.sh` helper; plain `openssl` works too). Then:

```bash
# server
flower-superlink --host 0.0.0.0 --port 8000 --disable-runtime-dependency-installation \
    --ssl-ca-certfile certificates/ca.crt \
    --ssl-certfile certificates/server.pem \
    --ssl-keyfile certificates/server.key
# each client (drop --insecure)
flower-supernode --superlink 192.168.1.10:8000 --root-certificates certificates/ca.crt \
    --node-config "partition-id=0 num-partitions=3"
# flwr CLI connection with TLS
python scripts/set_connection.py lab-tls 192.168.1.10:8000 --root-cert certificates/ca.crt
```

**SuperNode authentication (only registered devices may join)**:

```bash
# on each client: create an EC P-384 key pair in SSH format
ssh-keygen -t ecdsa -b 384 -N "" -f keys/supernode      # -> keys/supernode, keys/supernode.pub
# server: start the SuperLink with TLS (as above) plus
#     --enable-supernode-auth
# register each device's public key from the flwr CLI
flwr supernode register keys/supernode.pub lab-tls
# client: start with its private key
flower-supernode ... --auth-supernode-private-key keys/supernode
```

References: <https://flower.ai/docs/framework/how-to-enable-tls-connections.html>
and <https://flower.ai/docs/framework/how-to-authenticate-supernodes.html>.
Keep `certificates/` and `keys/` out of version control (already in `.gitignore`).

## 9. Choosing model, dataset, strategy and non-IID data

**Models** (`model=`), all created with random weights, nothing downloaded:

| Name | Parameters | Notes |
|---|---|---|
| `cnn` | about 0.15 M | 2 conv + 2 linear layers; fast on CPU and Raspberry Pi |
| `resnet18` | about 11 M | ResNet-18 with a 3x3 first conv and no max-pool (small-image variant) |
| `mobilenet_v2` | about 2.2 M | MobileNetV2 with a stride-1 first conv; good for edge devices with some compute |

**Datasets** (`dataset=`), downloaded from the Hugging Face Hub on first use:

| Name | HF id | Images | Classes |
|---|---|---|---|
| `mnist` | `ylecun/mnist` | 60k train / 10k test, 28x28 grey | 10 |
| `fashion_mnist` | `zalando-datasets/fashion_mnist` | 60k / 10k, 28x28 grey | 10 |
| `cifar10` | `uoft-cs/cifar10` | 50k / 10k, 32x32 colour | 10 |
| `cifar100` | `uoft-cs/cifar100` | 50k / 10k, 32x32 colour | 100 |

**Suggested combinations**

| Devices | Setting | Rounds | Notes |
|---|---|---|---|
| Raspberry Pi / old laptops | `model='cnn' dataset='mnist'` | 5-10 | add `max-samples-per-client=3000` if slow |
| Laptops (CPU) | `model='cnn' dataset='fashion_mnist'` or `cifar10` | 10-20 | |
| Mixed laptops + Jetson | `model='mobilenet_v2' dataset='cifar10'` | 20-30 | `batch-size=32` |
| GPU workstations | `model='resnet18' dataset='cifar10'` or `cifar100` | 20-50 | `batch-size=64`, `local-epochs=2` |

**Strategies** (`strategy=`), all from `flwr.serverapp.strategy`:

| Name | Idea | Extra setting |
|---|---|---|
| `fedavg` | weighted average of client models | none |
| `fedprox` | FedAvg + proximal term on the client loss, keeps clients near the global model (helps with non-IID) | `proximal-mu` (0.001 - 0.1) |
| `fedavgm` | FedAvg + server-side momentum | `server-momentum` (0.9) |
| `fedadam` | server-side Adam on the averaged update; best with `cnn` (see note) | `server-lr` (0.001 - 0.01) |

Note on FedAdam: it moves every weight by roughly `server-lr` per round. For the
BatchNorm models (`resnet18`, `mobilenet_v2`) the BatchNorm statistics are
therefore averaged plainly instead (class `FedAdamBN` in `server_app.py`). Even
so, FedAdam on deep models trained from scratch needs many rounds and some
tuning of `server-lr`; for short lab runs with those models prefer `fedavg`,
`fedprox` or `fedavgm`. With FedAdam the log shows `aggregate_train` twice per
round; that is expected.

**Data partitioning**: `partitioning='iid'` gives each device a random equal
share. `partitioning='dirichlet'` gives label-skewed shares (some devices see
mostly a few classes), controlled by `dirichlet-alpha`: 100 is nearly IID,
1.0 is mild, 0.3 strong, 0.1 extreme. A classic classroom experiment:

```bash
flwr run . lab --stream --run-config "partitioning='iid' num-server-rounds=10 min-nodes=3"
flwr run . lab --stream --run-config "partitioning='dirichlet' dirichlet-alpha=0.1 num-server-rounds=10 min-nodes=3"
flwr run . lab --stream --run-config "partitioning='dirichlet' dirichlet-alpha=0.1 strategy='fedprox' proximal-mu=0.01 num-server-rounds=10 min-nodes=3"
```

Every device builds the same partitioning from the same seed (42) and then
picks its own shard by `partition-id`, so shards never overlap. For this to
hold, `num-partitions` must be the same on all devices.

## 10. Configuration reference

**Run config** (`[tool.flwr.app.config]` in `pyproject.toml`; override with
`--run-config "key=value key2='text'"`; strings need single quotes):

| Key | Default | Meaning |
|---|---|---|
| `model` | `"cnn"` | `cnn`, `resnet18`, `mobilenet_v2` |
| `dataset` | `"mnist"` | `mnist`, `fashion_mnist`, `cifar10`, `cifar100` |
| `partitioning` | `"iid"` | `iid` or `dirichlet` |
| `dirichlet-alpha` | `0.5` | non-IID strength (dirichlet only) |
| `strategy` | `"fedavg"` | `fedavg`, `fedprox`, `fedavgm`, `fedadam` |
| `num-server-rounds` | `5` | federated rounds |
| `fraction-train` | `1.0` | share of connected devices used for training each round |
| `fraction-evaluate` | `1.0` | share of devices doing local validation each round (0 to skip) |
| `min-nodes` | `2` | minimum devices to train/evaluate; the run waits for them |
| `proximal-mu` | `0.01` | FedProx only |
| `server-momentum` | `0.9` | FedAvgM only |
| `server-lr` | `0.01` | FedAdam only |
| `local-epochs` | `1` | local epochs per round on each device |
| `batch-size` | `32` | local batch size |
| `lr` | `0.01` | client SGD learning rate (momentum 0.9) |
| `max-samples-per-client` | `0` | cap on each shard (0 = all); for slow devices / quick tests |
| `device` | `"auto"` | `auto` (cuda, then mps, then cpu), or force `cuda` / `mps` / `cpu` |
| `max-test-samples` | `0` | cap on the server test set (0 = all) |
| `output-dir` | `"outputs"` | results folder, relative to where the SuperLink was started |

The run config is the same on every device. Note that `device` is applied by
every device, so `device='cuda'` would fail on a CPU-only client; leave it on `auto`.

**Node config** (per device, `flower-supernode --node-config`):

| Key | Meaning |
|---|---|
| `partition-id` | this device's shard, 0 .. N-1, different on every device |
| `num-partitions` | N, the same on every device |

**Script arguments**

| Script | Arguments |
|---|---|
| `scripts/start_server.sh` | `[PORT]` (default 8000) |
| `scripts/start_client.sh` | `SERVER_IP[:PORT] PARTITION_ID NUM_PARTITIONS [LOCAL_PORT]` |
| `scripts/run_local_test.sh` | `[NUM_CLIENTS] ["RUN_CONFIG"]`, env `SIM_GPUS` |
| `scripts/dry_run_local.sh` | `start [N]` or `stop` |
| `scripts/set_connection.py` | `NAME HOST:PORT [--root-cert CA.crt]` |
| `scripts/prefetch_data.py` | `DATASET [DATASET ...]` |

## 11. Troubleshooting

**SuperNode keeps printing connection errors / "connection refused"**
- Is the SuperLink running, and started with `--host 0.0.0.0` (the script does)?
- Correct IP and port 8000? Test with `nc -zv <server-ip> 8000`.
- Firewall on the server (Section 7.2). Some campus Wi-Fi networks isolate
  clients from each other; use a wired LAN or a phone hotspot/own router.
- Insecure on one side and TLS on the other does not work: both need
  `--insecure`, or both need certificates.

**`flwr run` says it cannot connect**: the connection name/address in
`~/.flwr/config.toml` is wrong (`flwr config list`), or port 8000 is blocked
from the machine where you run `flwr`.

**The run starts but nothing happens**: fewer devices are connected than
`min-nodes`. Check with `flwr supernode list lab`; lower `min-nodes` or start
more SuperNodes.

**Version mismatch**: all machines must run the same `flwr` (`flwr --version`,
`flower-supernode --version`). Mixed versions give protocol errors. Different
torch versions across devices are fine.

**`Address already in use`**: another SuperLink/SuperNode is still running.
Stop it (Ctrl+C, or `scripts/dry_run_local.sh stop`), or for two SuperNodes on
one machine give the second a different local port: `scripts/start_client.sh IP 1 3 9095`.

**CUDA out of memory on a client**: the error is reported to the server and
that device is skipped for the round (`Received 2 results and 1 failures`); the
run continues. Lower `batch-size`, use a smaller model, or check `nvidia-smi`
for other jobs on the GPU. A failed client can be forced to CPU only by giving
it a CPU-only PyTorch or `CUDA_VISIBLE_DEVICES=""` before starting its SuperNode.

**Slow devices hold up every round**: each round waits for all sampled devices.
Use `max-samples-per-client=2000`, `local-epochs=1`, a smaller model, or
`fraction-train=0.5` (only half the devices train per round). A device that
never answers makes the round wait up to the strategy timeout (1 hour).

**Dataset download fails / behind a proxy**: datasets come from
`huggingface.co`. Before starting the SuperNode set
`export HTTPS_PROXY=http://proxy:port` (and `HTTP_PROXY`). Variables must be set
in the terminal that starts the SuperNode, because the ClientApp inherits its
environment. Alternatively run `python scripts/prefetch_data.py mnist cifar10`
on each device while online, then `export HF_DATASETS_OFFLINE=1`. A Hugging Face
mirror can be selected with `HF_ENDPOINT`. The warning "You are sending
unauthenticated requests to the HF Hub" is harmless.

**`uv sync failed` / Exit Code 608**: the SuperLink was started without
`--disable-runtime-dependency-installation` (or you used the built-in
`flwr run . local`), so Flower tried to install the app's dependencies into a
fresh environment. Use the scripts in this project.

**Where are my results?** On the server, in `outputs/` below the folder where
`start_server.sh` was run. The exact path is printed at the end of the run
(`flwr log <run-id> lab --show`).

**Windows**: use PowerShell commands (Section 7). If `flower-supernode` is not
found, the venv is not activated. Apple Silicon Macs use the `mps` GPU automatically.

## 12. Project structure

```
flower_fl_multidevice/
|-- README.md                    this manual
|-- pyproject.toml               Flower App definition + default run config
|-- requirements.txt             pinned flwr / flwr-datasets versions
|-- .gitignore
|-- config/
|   `-- flwr_config_example.toml example of ~/.flwr/config.toml connections
|-- fedmd/
|   |-- __init__.py
|   |-- models.py                cnn, resnet18, mobilenet_v2
|   |-- task.py                  device choice, data loading/partitioning, train, test
|   |-- client_app.py            ClientApp: @app.train and @app.evaluate
|   `-- server_app.py            ServerApp: strategy, central evaluation, saving results
`-- scripts/
    |-- start_server.sh          SuperLink on the server
    |-- start_client.sh          SuperNode on a client device
    |-- run_local_test.sh        Step 0: simulation on one machine
    |-- dry_run_local.sh         Step 1: SuperLink + N SuperNodes on localhost
    |-- set_connection.py        add a connection to ~/.flwr/config.toml
    `-- prefetch_data.py         optional: download datasets in advance
```

Created at run time (not shipped): `outputs/` (results), `logs/` (scripts'
logs), `~/.flwr/` (Flower's config, installed apps), `~/.cache/huggingface/` (datasets).
