"""Driving-condition domains for domain-incremental scenarios (scenario.type=domain_il).

CIFAR-10-C-style corruptions (Hendrycks & Dietterich, 2019), applied on the fly to any workload
(1 or 3 channels, any size), on the image in [0, 1] before normalisation. Each image's corruption
is fixed by (seed, domain, index of the image in the original dataset), so a test image looks the
same at every evaluation, a training image the same in every epoch (augmentation still varies), and
two vehicles never share a noise pattern unless they hold the same image.

    clear  no change
    night  darker + sensor noise
    fog    blend with a smooth, bright haze map
    rain   bright slanted streaks + slight dimming
    blur   horizontal motion blur
"""

import zlib
from typing import Callable, Dict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset
from torchvision import transforms


def _clear(x: torch.Tensor, s: int, g: torch.Generator) -> torch.Tensor:
    return x


def _night(x, s, g):
    brightness = [0.7, 0.55, 0.4, 0.3, 0.2][s - 1]
    sigma = [0.02, 0.04, 0.06, 0.08, 0.10][s - 1]
    return x * brightness + sigma * torch.randn(x.shape, generator=g)


def _fog(x, s, g):
    strength = [0.3, 0.5, 0.8, 1.1, 1.5][s - 1]
    _, h, w = x.shape
    grid = torch.rand(1, 1, 4, 4, generator=g)
    haze = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)[0]
    haze = 0.6 + 0.4 * haze
    return (x + strength * haze) / (1.0 + strength)


def _rain(x, s, g):
    density = [0.01, 0.02, 0.03, 0.04, 0.05][s - 1]
    length = [3, 3, 5, 5, 7][s - 1]
    _, h, w = x.shape
    drops = (torch.rand(1, 1, h, w, generator=g) < density).float()
    kernel = torch.zeros(1, 1, length, length)
    for i in range(length):                      # slanted streak
        kernel[0, 0, i, min(length - 1, i // 2 + length // 4)] = 1.0
    streaks = F.conv2d(drops, kernel, padding=length // 2)[0].clamp(0, 1)
    return x * 0.85 + 0.6 * streaks


def _blur(x, s, g):
    length = [3, 5, 7, 9, 11][s - 1]
    c = x.shape[0]
    kernel = torch.full((c, 1, 1, length), 1.0 / length)
    padded = F.pad(x[None], (length // 2, length // 2, 0, 0), mode="replicate")
    return F.conv2d(padded, kernel, groups=c)[0]


CORRUPTIONS: Dict[str, Callable] = {"clear": _clear, "night": _night, "fog": _fog, "rain": _rain, "blur": _blur}


def corrupt(x01: torch.Tensor, domain: str, severity: int, g: torch.Generator) -> torch.Tensor:
    """Corruption of one image in [0, 1] (C x H x W); result clamped to [0, 1]."""
    return CORRUPTIONS[domain](x01, severity, g).clamp(0.0, 1.0)


def _find_normalize(ds):
    while hasattr(ds, "dataset"):
        ds = ds.dataset
    tf = getattr(ds, "transform", None)
    for t in getattr(tf, "transforms", [tf]):
        if isinstance(t, transforms.Normalize):
            return torch.tensor(t.mean).view(-1, 1, 1), torch.tensor(t.std).view(-1, 1, 1)
    return None, None


def root_index(ds, i: int) -> int:
    """Index in the original dataset of item i of a (possibly nested) Subset."""
    while isinstance(ds, Subset):
        i = int(ds.indices[i])
        ds = ds.dataset
    return int(i)


class CorruptedDataset(Dataset):
    """Wraps a dataset whose items are normalised image tensors: un-normalises, corrupts, re-normalises.
    `dataset` is kept as an attribute so the root dataset (and its transform) stays reachable."""

    def __init__(self, dataset, domain: str, severity: int, seed: int):
        if domain not in CORRUPTIONS:
            raise ValueError(f"unknown domain {domain!r}; available {sorted(CORRUPTIONS)}")
        self.dataset = dataset
        self.domain = domain
        self.severity = int(severity)
        self.seed = int(seed) ^ zlib.crc32(domain.encode())
        self.mean, self.std = _find_normalize(dataset)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i):
        x, y = self.dataset[i]
        if self.domain == "clear":
            return x, y
        g = torch.Generator().manual_seed((self.seed * 1_000_003 + root_index(self.dataset, i)) % (2 ** 63))
        if self.mean is not None:
            x01 = x * self.std + self.mean
            return (corrupt(x01, self.domain, self.severity, g) - self.mean) / self.std, y
        return corrupt(x, self.domain, self.severity, g), y
