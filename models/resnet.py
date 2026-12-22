"""ResNet-18 / ResNet-34 (torchvision architecture), optionally ImageNet-pretrained.

The same architecture is used with and without pretrained weights, so `model.init` ablates the
initialisation only. For inputs <= 64 px the 7x7 stem runs at stride 1 and the max-pool is dropped,
so a 32x32 image reaches the last stage at 4x4 (the usual CIFAR adaptation); every pretrained weight
is kept. A different number of input channels replaces conv1 (randomly initialised). The head is a
fresh Linear. Pretrained weights are cached under $TORCH_HOME (default ~/.cache/torch).
"""

import torch.nn as nn
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18 as tv_resnet18, resnet34 as tv_resnet34

_BUILDERS = {
    18: (tv_resnet18, ResNet18_Weights.IMAGENET1K_V1),
    34: (tv_resnet34, ResNet34_Weights.IMAGENET1K_V1),
}


def _resnet(depth: int, num_classes: int, in_channels: int, input_size: int, pretrained: bool) -> nn.Module:
    builder, weights = _BUILDERS[depth]
    model = builder(weights=weights if pretrained else None)
    if in_channels != 3:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if input_size <= 64:
        model.conv1.stride = (1, 1)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def resnet18(num_classes: int = 10, in_channels: int = 3, input_size: int = 32, pretrained: bool = False) -> nn.Module:
    return _resnet(18, num_classes, in_channels, input_size, pretrained)


def resnet34(num_classes: int = 10, in_channels: int = 3, input_size: int = 32, pretrained: bool = False) -> nn.Module:
    return _resnet(34, num_classes, in_channels, input_size, pretrained)
