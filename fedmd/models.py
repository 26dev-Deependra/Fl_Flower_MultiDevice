"""Model zoo: three popular image classifiers, all created from scratch.

Every model is built with random weights (weights=None), so nothing is
downloaded. Each builder takes the number of input channels (1 for MNIST /
Fashion-MNIST, 3 for CIFAR) and the number of classes.
"""

import torch.nn as nn
from torchvision.models import mobilenet_v2, resnet18


class SimpleCNN(nn.Module):
    """Two conv layers + two linear layers. Fast enough for a Raspberry Pi."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(4),          # works for 28x28 and 32x32 inputs
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(in_channels: int, num_classes: int) -> nn.Module:
    """ResNet-18 adapted for small (28-32 px) images.

    The ImageNet version starts with a 7x7 stride-2 conv and a max-pool, which
    shrink a 32x32 image to 8x8 before the first block. For small images we use
    a 3x3 stride-1 conv and drop the max-pool (the usual "CIFAR ResNet" trick).
    """
    net = resnet18(weights=None, num_classes=num_classes)
    net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


def build_mobilenet_v2(in_channels: int, num_classes: int) -> nn.Module:
    """MobileNetV2 with a stride-1 first conv so small images are not over-shrunk."""
    net = mobilenet_v2(weights=None, num_classes=num_classes)
    net.features[0][0] = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)
    return net


MODELS = {
    "cnn": SimpleCNN,
    "resnet18": build_resnet18,
    "mobilenet_v2": build_mobilenet_v2,
}


def get_model(name: str, in_channels: int, num_classes: int) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose one of: {', '.join(MODELS)}")
    return MODELS[name](in_channels, num_classes)
