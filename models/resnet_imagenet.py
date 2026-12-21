"""ImageNet-pretrained ResNet-18 (torchvision), adapted to small inputs without discarding weights.

For inputs <= 64 px the 7x7 stem runs at stride 1 and the max-pool is dropped, so a 32x32 image
reaches layer4 at 4x4 (the usual CIFAR adaptation); every pretrained weight is kept. A different
number of input channels replaces conv1 (randomly initialised). The head is a fresh Linear.
Weights are cached under $TORCH_HOME (default ~/.cache/torch).
"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def resnet18_imagenet(num_classes: int = 10, in_channels: int = 3, input_size: int = 32) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if in_channels != 3:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if input_size <= 64:
        model.conv1.stride = (1, 1)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
