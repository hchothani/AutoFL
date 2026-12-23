"""
utils/prototypes.py
========================================================================================
Single source of truth for how a "data signature" (prototype) is produced.

The same three steps must be used by the training workers (to build the context bank)
and by the evaluator (to route unlabeled test vehicles), otherwise test-time prototypes
would live in a different space from the bank they are compared against:

  1. raw prototype   = mean of the classifier-head input features over the vehicle's data
  2. client transform = optional centering + orthogonal projection (context.compression)
  3. server transform = L2 normalisation onto the unit hypersphere
========================================================================================
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from utils.compression_utils import compress_prototype


def unpack_batch(batch: Any, device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Returns (images, labels) on device for dict- or tuple-style batches; (None, None) otherwise."""
    if isinstance(batch, dict):
        images = batch.get("img", batch.get("x"))
        labels = batch.get("label", batch.get("y"))
    elif isinstance(batch, (tuple, list)):
        images, labels = batch[0], batch[1]
    else:
        return None, None
    return images.to(device), (labels.to(device) if labels is not None else None)


def flatten_features(feats: torch.Tensor) -> np.ndarray:
    """Classifier-input features as a (batch, D) float32 numpy array."""
    arr = feats.detach().float().cpu().numpy()
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def client_transform(raw_proto: np.ndarray, comp_cfg: Optional[Dict[str, Any]]) -> np.ndarray:
    """What a vehicle applies before upload: optional centering + projection."""
    comp_cfg = comp_cfg or {}
    if comp_cfg.get("enabled", False):
        return compress_prototype(
            raw_proto,
            target_dim=comp_cfg.get("target_dim", 84),
            centering=comp_cfg.get("centering", True),
            seed=comp_cfg.get("seed", 42),
        )
    return np.asarray(raw_proto, dtype=np.float32)


def server_normalize(proto: np.ndarray) -> np.ndarray:
    """What the RSU applies on receipt: unit L2 norm (no-op for zero vectors)."""
    proto = np.asarray(proto, dtype=np.float32)
    norm = np.linalg.norm(proto)
    return proto / norm if norm > 1e-8 else proto


def finalize_prototype(raw_proto: np.ndarray, comp_cfg: Optional[Dict[str, Any]], normalize: bool = True) -> np.ndarray:
    """Full client + server pipeline: the vector that is compared against the context bank.
    normalize=False (context.prototype.normalize ablation) skips the server's L2 normalisation."""
    proto = client_transform(raw_proto, comp_cfg)
    return server_normalize(proto) if normalize else np.asarray(proto, dtype=np.float32)


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """1 - cosine similarity; 1.0 (max distance) when either vector is zero."""
    norm_a, norm_b = np.linalg.norm(vec_a), np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 1.0
    sim = np.dot(vec_a, vec_b) / (norm_a * norm_b)
    return 1.0 - float(np.clip(sim, -1.0, 1.0))
