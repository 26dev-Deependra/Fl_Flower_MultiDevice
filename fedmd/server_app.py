"""ServerApp: the code that coordinates training. It runs next to the SuperLink.

Each round the strategy (1) samples connected devices, (2) sends them the
global model, (3) aggregates their updates and (4) evaluates the new global
model on the official test split here on the server.
"""

import csv
import json
import time
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAdam, FedAvg, FedAvgM, FedProx

from fedmd.models import get_model
from fedmd.task import dataset_info, get_device, load_test_data, test

app = ServerApp()


class FedAdamBN(FedAdam):
    """FedAdam that plainly averages BatchNorm statistics.

    FedAdam moves every array by roughly +-server-lr per round. That is right
    for weights, but wrong for BatchNorm running means/variances (used by
    resnet18 and mobilenet_v2): they would barely change and the model would
    stay at chance level. So we take those few arrays from a plain FedAvg.
    """

    def aggregate_train(self, server_round, replies):
        replies = list(replies)
        averaged, _ = FedAvg.aggregate_train(self, server_round, replies)
        arrays, metrics = super().aggregate_train(server_round, replies)
        if arrays is not None:
            for key in arrays:
                if "running_" in key or "num_batches_tracked" in key:
                    arrays[key] = averaged[key]
        return arrays, metrics


def build_strategy(cfg):
    """Create the aggregation strategy chosen in the run config."""
    common = dict(
        fraction_train=float(cfg["fraction-train"]),
        fraction_evaluate=float(cfg["fraction-evaluate"]),
        min_train_nodes=int(cfg["min-nodes"]),
        min_evaluate_nodes=int(cfg["min-nodes"]),
        min_available_nodes=int(cfg["min-nodes"]),  # wait until this many devices are connected
    )
    name = cfg["strategy"]
    if name == "fedavg":
        return FedAvg(**common)
    if name == "fedprox":     # FedAvg + proximal term on the clients
        return FedProx(**common, proximal_mu=float(cfg["proximal-mu"]))
    if name == "fedavgm":     # FedAvg + server-side momentum
        return FedAvgM(**common, server_momentum=float(cfg["server-momentum"]))
    if name == "fedadam":     # server-side Adam on the averaged update
        return FedAdamBN(**common, eta=float(cfg["server-lr"]))
    raise ValueError("strategy must be one of: fedavg, fedprox, fedavgm, fedadam")


@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = context.run_config
    _, _, _, num_classes, channels = dataset_info(cfg["dataset"])
    device = get_device(cfg["device"])
    print(f"[server] model={cfg['model']} dataset={cfg['dataset']} strategy={cfg['strategy']} "
          f"partitioning={cfg['partitioning']} rounds={cfg['num-server-rounds']} device={device}")

    # 1. Initial global model (random weights, same seed every run)
    torch.manual_seed(0)
    net = get_model(cfg["model"], channels, num_classes)
    initial_arrays = ArrayRecord(net.state_dict())

    # 2. Centralised evaluation on the official test split, called every round
    test_loader = load_test_data(cfg["dataset"], max_samples=int(cfg["max-test-samples"]))

    def central_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        net.load_state_dict(arrays.to_torch_state_dict())
        loss, acc = test(net, test_loader, device)
        print(f"[server] round {server_round}: test-loss={loss:.4f} test-acc={acc:.4f}")
        return MetricRecord({"test-loss": loss, "test-acc": acc})

    # 3. Run federated training
    strategy = build_strategy(cfg)
    t0 = time.time()
    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        num_rounds=int(cfg["num-server-rounds"]),
        train_config=ConfigRecord({"lr": float(cfg["lr"])}),
        evaluate_fn=central_evaluate,
    )
    seconds = time.time() - t0

    # 4. Save the final model and the per-round metrics
    save_results(cfg, result, seconds)


def save_results(cfg, result, seconds):
    """Write final_model.pt, metrics.csv and metrics.json into outputs/<run name>/."""
    run_name = time.strftime("%Y%m%d-%H%M%S") + f"_{cfg['model']}_{cfg['dataset']}_{cfg['strategy']}"
    out_dir = Path(cfg["output-dir"]).expanduser().resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(result.arrays.to_torch_state_dict(), out_dir / "final_model.pt")

    # Merge the three metric sources into one row per round
    rows = {}
    for source in (result.train_metrics_clientapp,       # averaged client training metrics
                   result.evaluate_metrics_clientapp,    # averaged client validation metrics
                   result.evaluate_metrics_serverapp):   # server test-set metrics
        for rnd, metrics in source.items():
            rows.setdefault(rnd, {"round": rnd}).update(dict(metrics))
    rows = [rows[r] for r in sorted(rows)]

    columns = sorted({k for row in rows for k in row} - {"round"})
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["round"] + columns)
        writer.writeheader()
        writer.writerows(rows)

    summary = {"config": dict(cfg), "seconds": round(seconds, 1), "rounds": rows}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[server] finished in {seconds:.0f} s. Results saved to {out_dir}")
