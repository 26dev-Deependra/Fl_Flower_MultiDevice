"""ClientApp: the code that runs on every device (SuperNode).

Each device knows two things about itself from its node-config:
    partition-id    which shard of the dataset it owns (0, 1, 2, ...)
    num-partitions  how many shards the dataset is cut into (= number of devices)
In simulation Flower sets these automatically; on real devices you pass them
to flower-supernode with --node-config (see scripts/start_client.sh).
"""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedmd.models import get_model
from fedmd.task import dataset_info, get_device, load_client_data, test, train

app = ClientApp()


def _setup(msg: Message, context: Context):
    """Build the model, load the global weights and this device's data."""
    cfg = context.run_config            # same values on every device (from pyproject / --run-config)
    node = context.node_config          # different on every device
    _, _, _, num_classes, channels = dataset_info(cfg["dataset"])

    net = get_model(cfg["model"], channels, num_classes)
    net.load_state_dict(msg.content["arrays"].to_torch_state_dict())

    train_loader, val_loader = load_client_data(
        dataset=cfg["dataset"],
        partition_id=int(node["partition-id"]),
        num_partitions=int(node["num-partitions"]),
        partitioning=cfg["partitioning"],
        alpha=float(cfg["dirichlet-alpha"]),
        batch_size=int(cfg["batch-size"]),
        max_samples=int(cfg["max-samples-per-client"]),
    )
    return net, train_loader, val_loader, get_device(cfg["device"])


@app.train()
def train_fn(msg: Message, context: Context):
    """Receive the global model, train it locally, send the update back."""
    net, train_loader, _, device = _setup(msg, context)
    server_cfg = msg.content["config"]   # sent by the strategy each round

    loss = train(
        net, train_loader,
        epochs=int(context.run_config["local-epochs"]),
        lr=float(server_cfg["lr"]),
        device=device,
        proximal_mu=float(server_cfg.get("proximal-mu", 0.0)),  # only FedProx sends this
    )

    metrics = {"train-loss": loss, "num-examples": len(train_loader.dataset)}
    reply = RecordDict({"arrays": ArrayRecord(net.state_dict()),
                        "metrics": MetricRecord(metrics)})
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return Message(content=reply, reply_to=msg)


@app.evaluate()
def evaluate_fn(msg: Message, context: Context):
    """Evaluate the global model on this device's local validation split."""
    net, _, val_loader, device = _setup(msg, context)
    loss, acc = test(net, val_loader, device)
    metrics = {"eval-loss": loss, "eval-acc": acc, "num-examples": len(val_loader.dataset)}
    return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=msg)
