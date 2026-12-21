"""Everything that is not Flower: device choice, data loading, training, testing.

Datasets are fetched from the Hugging Face Hub by Flower Datasets the first
time they are used and then cached on disk (default ~/.cache/huggingface).
Nothing is shipped with this code.
"""

import torch
import torch.nn as nn
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner
from torch.utils.data import DataLoader
from torchvision import transforms

# name -> (Hugging Face id, image column, label column, classes, channels)
DATASETS = {
    "mnist":         ("ylecun/mnist",                  "image", "label",      10, 1),
    "fashion_mnist": ("zalando-datasets/fashion_mnist", "image", "label",      10, 1),
    "cifar10":       ("uoft-cs/cifar10",               "img",   "label",      10, 3),
    "cifar100":      ("uoft-cs/cifar100",              "img",   "fine_label", 100, 3),
}

SEED = 42  # every device must use the same seed so that the shards do not overlap


def dataset_info(name: str):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose one of: {', '.join(DATASETS)}")
    return DATASETS[name]


def get_device(preference: str = "auto") -> torch.device:
    """Pick the best available accelerator: CUDA GPU, Apple MPS, else CPU."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_transform(name: str):
    """Convert the Hugging Face rows (PIL images) into normalised tensors."""
    _, img_key, label_key, _, channels = dataset_info(name)
    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * channels, [0.5] * channels),
    ])

    def apply(batch):
        return {
            "x": [to_tensor(img) for img in batch[img_key]],
            "y": batch[label_key],
        }

    return apply


def _collate(rows):
    return torch.stack([r["x"] for r in rows]), torch.tensor([r["y"] for r in rows])


# One FederatedDataset per process, so the partitioning is computed only once
_FDS_CACHE = {}


def load_client_data(dataset: str, partition_id: int, num_partitions: int,
                     partitioning: str, alpha: float, batch_size: int,
                     max_samples: int = 0):
    """Return (train_loader, val_loader) for THIS device's shard of the data.

    partitioning = "iid"       -> every device gets a random, equal-sized shard
    partitioning = "dirichlet" -> label-skewed shards; smaller alpha = more skew
    """
    hf_id, _, label_key, _, _ = dataset_info(dataset)
    key = (dataset, num_partitions, partitioning, alpha)
    if key not in _FDS_CACHE:
        if partitioning == "iid":
            partitioner = IidPartitioner(num_partitions=num_partitions)
        elif partitioning == "dirichlet":
            partitioner = DirichletPartitioner(num_partitions=num_partitions,
                                               partition_by=label_key,
                                               alpha=alpha, seed=SEED)
        else:
            raise ValueError("partitioning must be 'iid' or 'dirichlet'")
        _FDS_CACHE[key] = FederatedDataset(dataset=hf_id, seed=SEED,
                                           partitioners={"train": partitioner})

    partition = _FDS_CACHE[key].load_partition(partition_id, "train")
    if max_samples > 0:                       # optional cap for slow devices / quick tests
        partition = partition.select(range(min(max_samples, len(partition))))

    # 80 % of the shard for local training, 20 % for local validation
    split = partition.train_test_split(test_size=0.2, seed=SEED)
    tf = _make_transform(dataset)
    train = split["train"].with_transform(tf)
    val = split["test"].with_transform(tf)
    return (DataLoader(train, batch_size=batch_size, shuffle=True, collate_fn=_collate),
            DataLoader(val, batch_size=batch_size, collate_fn=_collate))


def load_test_data(dataset: str, batch_size: int = 256, max_samples: int = 0):
    """The official test split, used by the server for centralised evaluation."""
    hf_id = dataset_info(dataset)[0]
    fds = FederatedDataset(dataset=hf_id, partitioners={"train": 1})
    test = fds.load_split("test")
    if max_samples > 0:
        test = test.select(range(min(max_samples, len(test))))
    return DataLoader(test.with_transform(_make_transform(dataset)),
                      batch_size=batch_size, collate_fn=_collate)


def train(net, loader, epochs, lr, device, proximal_mu=0.0):
    """Plain local SGD. With proximal_mu > 0 it adds the FedProx term
    (mu/2) * ||w - w_global||^2, which keeps each device close to the global model."""
    net.to(device).train()
    global_params = [p.detach().clone() for p in net.parameters()]
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    total_loss, steps = 0.0, 0
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(net(x), y)
            if proximal_mu > 0:
                prox = sum((p - g).pow(2).sum() for p, g in zip(net.parameters(), global_params))
                loss = loss + 0.5 * proximal_mu * prox
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
    return total_loss / max(steps, 1)


@torch.no_grad()
def test(net, loader, device):
    """Return (average loss, accuracy) of the model on a data loader."""
    net.to(device).eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = net(x)
        loss += criterion(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return loss / max(n, 1), correct / max(n, 1)
