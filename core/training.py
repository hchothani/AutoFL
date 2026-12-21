"""Local vehicle training and data-signature (prototype) computation.

Shared by the async Ray worker and the sync Flower client so both run identical code.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import torch

from utils.compression_utils import find_classifier_module
from utils.optim import build_optimizer
from utils.prototypes import client_transform, flatten_features, unpack_batch


def load_arrays(model: torch.nn.Module, arrays: List[np.ndarray]) -> None:
    """Loads a flat list of arrays (state_dict order) into the model."""
    state_dict = model.state_dict()
    for key, p in zip(state_dict.keys(), arrays):
        state_dict[key] = torch.tensor(p)
    model.load_state_dict(state_dict)


def model_arrays(model: torch.nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def local_train(
    model: torch.nn.Module,
    loader,
    epochs: int,
    optimizer_cfg: Dict[str, Any],
    device: torch.device,
    norm_mode: str = "train",
) -> float:
    """Plain supervised local training. Returns the mean batch loss.

    norm_mode="frozen" keeps BatchNorm/InstanceNorm layers in eval mode (running statistics are
    used, not updated); their affine weights are still trained."""
    model.train()
    if norm_mode == "frozen":
        for m in model.modules():
            if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.instancenorm._InstanceNorm)):
                m.eval()
    elif norm_mode != "train":
        raise ValueError(f"Unknown norm_mode '{norm_mode}'")
    optimizer = build_optimizer(model.parameters(), optimizer_cfg)
    criterion = torch.nn.CrossEntropyLoss()

    total_loss, num_batches = 0.0, 0
    for _ in range(epochs):
        for batch in loader:
            images, labels = unpack_batch(batch, device)
            if images is None:
                continue
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

    # Free optimizer state and gradients (prevents VRAM accumulation across dispatches)
    model.zero_grad(set_to_none=True)
    del optimizer
    return total_loss / max(num_batches, 1)


def compute_prototype(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    compression_cfg: Optional[Dict[str, Any]],
) -> Optional[np.ndarray]:
    """The vehicle's data signature: mean classifier-input feature over its data (eval mode),
    passed through the client-side transform (optional centering + projection).
    The server applies L2 normalisation on receipt (see utils/prototypes.py)."""
    model.eval()
    feature_sum, feature_count = None, 0

    def hook(module, inp, out):
        nonlocal feature_sum, feature_count
        feats = flatten_features(inp[0])
        feature_sum = feats.sum(axis=0) if feature_sum is None else feature_sum + feats.sum(axis=0)
        feature_count += feats.shape[0]

    handle = find_classifier_module(model).register_forward_hook(hook)
    try:
        with torch.no_grad():
            for batch in loader:
                images, _ = unpack_batch(batch, device)
                if images is not None:
                    model(images)
    finally:
        handle.remove()

    if feature_count == 0:
        return None
    return client_transform(feature_sum / feature_count, compression_cfg)
