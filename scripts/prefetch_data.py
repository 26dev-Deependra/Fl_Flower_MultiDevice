"""Optional: download datasets into the local Hugging Face cache ahead of time.

Useful before a lab session with slow internet. Run it on every device (from
the project root) with the datasets you plan to use:

    python scripts/prefetch_data.py mnist cifar10

Afterwards the devices can even run offline with  export HF_DATASETS_OFFLINE=1
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `fedmd` importable

from flwr_datasets import FederatedDataset  # noqa: E402

from fedmd.task import DATASETS  # noqa: E402

names = sys.argv[1:] or ["mnist"]
for name in names:
    if name not in DATASETS:
        sys.exit(f"Unknown dataset '{name}'. Choose from: {', '.join(DATASETS)}")
    fds = FederatedDataset(dataset=DATASETS[name][0], partitioners={"train": 1})
    print(f"{name}: train={len(fds.load_split('train'))} test={len(fds.load_split('test'))} (cached)")
