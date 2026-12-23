"""Data signatures for context identification (context.signature = pretrained).

A vehicle describes its local data with a FIXED context encoder E (frozen ImageNet ResNet-18, small-
input stem, classifier removed), on un-augmented data, independently of the task model. Because E
never changes, signatures from different vehicles, phases and points in time live in one space:
differences come from the data only. (The previous design used each vehicle's freshly trained model:
there the model, not the data, dominated the signature; see scripts/context_detection_bakeoff.py.)

A signature is
    n      number of samples
    mu     per-dimension feature mean            } in the compressed space (fixed random projection
    var    per-dimension feature variance        } to compression.target_dim) when compression is on
    proto  mean feature through the client + server prototype pipeline (used by rule=cosine)

Rules (context.rule)
    t2      mean over dimensions of the two-sample t^2 between the vehicle and a context's pooled
            statistics; ~1 when both come from the same distribution. New context when > context.k.
    cosine  cosine distance between proto and the context prototype; new context when >= threshold.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn

from utils.compression_utils import get_orthogonal_projection_matrix
from utils.prototypes import cosine_distance, finalize_prototype, unpack_batch


# ──────────────────────────────────────────────────────────────────────────────
# Context encoder
# ──────────────────────────────────────────────────────────────────────────────

class ContextEncoder(nn.Module):
    """Frozen ImageNet ResNet-18 feature extractor (512-d), shared by every vehicle and the RSU."""

    def __init__(self, in_channels: int = 3, input_size: int = 32):
        super().__init__()
        from models.resnet import resnet18
        net = resnet18(num_classes=1, in_channels=3, input_size=input_size, pretrained=True)
        net.fc = nn.Identity()
        self.net = net.eval()
        self.in_channels = in_channels
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):  # always eval: BN statistics stay ImageNet's
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.net(x)

    @torch.no_grad()
    def features(self, batches: Iterable, device: torch.device) -> np.ndarray:
        """Per-sample features (float64) of loader batches or image tensors."""
        out = []
        for batch in batches:
            x = batch.to(device) if torch.is_tensor(batch) else unpack_batch(batch, device)[0]
            if x is not None and x.numel():
                out.append(self(x).double().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512))


def root_dataset(ds):
    while hasattr(ds, "dataset"):
        ds = ds.dataset
    return ds


@contextmanager
def clean_transform(dataset, transform):
    """Temporarily replaces the root dataset's transform (signatures use un-augmented data)."""
    root = root_dataset(dataset)
    original = root.transform
    root.transform = transform
    try:
        yield
    finally:
        root.transform = original


# ──────────────────────────────────────────────────────────────────────────────
# Signatures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Signature:
    n: int
    mu: np.ndarray
    var: np.ndarray
    proto: np.ndarray

    def to_dict(self) -> Dict[str, Any]:
        return {"n": self.n, "mu": self.mu.tolist(), "var": self.var.tolist(), "proto": self.proto.tolist()}


class SignatureMaker:
    """Turns per-sample encoder features into a Signature (projection fixed by compression.seed)."""

    def __init__(self, comp_cfg: Optional[Dict[str, Any]], feature_dim: int = 512, normalize: bool = True):
        self.comp_cfg = dict(comp_cfg or {})
        self.normalize = normalize  # context.prototype.normalize: unit-norm prototype (rule=cosine)
        self.W = None
        if self.comp_cfg.get("enabled", False) and feature_dim > self.comp_cfg.get("target_dim", 84):
            self.W = get_orthogonal_projection_matrix(feature_dim, self.comp_cfg["target_dim"],
                                                      self.comp_cfg.get("seed", 42)).astype(np.float64)

    def __call__(self, X: np.ndarray) -> Signature:
        X = np.asarray(X, dtype=np.float64)
        Z = X @ self.W.T if self.W is not None else X
        return Signature(
            n=int(len(X)),
            mu=Z.mean(0),
            var=Z.var(0),
            proto=finalize_prototype(X.mean(0), self.comp_cfg, self.normalize).astype(np.float64),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Context state + statistics (shared by the RSU's ContextBank and the evaluator)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ContextState:
    """Pooled sufficient statistics of every signature merged into a context, + EMA prototype."""
    n: float
    s1: np.ndarray       # sum of x
    s2: np.ndarray       # sum of x^2
    proto: np.ndarray    # EMA prototype (rule=cosine); unit-norm unless context.prototype.normalize=false

    @classmethod
    def from_signature(cls, sig: Signature) -> "ContextState":
        return cls(n=float(sig.n), s1=sig.mu * sig.n, s2=(sig.var + sig.mu ** 2) * sig.n, proto=sig.proto.copy())

    def merge(self, sig: Signature, ema: float, normalize: bool = True) -> None:
        self.n += sig.n
        self.s1 = self.s1 + sig.mu * sig.n
        self.s2 = self.s2 + (sig.var + sig.mu ** 2) * sig.n
        p = ema * self.proto + (1.0 - ema) * sig.proto
        norm = np.linalg.norm(p)
        self.proto = p / norm if normalize and norm > 1e-12 else p

    def copy(self) -> "ContextState":
        return ContextState(self.n, self.s1.copy(), self.s2.copy(), self.proto.copy())


def t2_statistic(sig: Signature, ctx: ContextState) -> float:
    """Mean over dimensions of the two-sample t^2 (pooled variance); ~1 under 'same distribution'."""
    mu_c = ctx.s1 / ctx.n
    var_c = np.maximum(ctx.s2 / ctx.n - mu_c ** 2, 0.0)
    pooled = (var_c * ctx.n + sig.var * sig.n) / (ctx.n + sig.n) + 1e-12
    return float(np.mean((sig.mu - mu_c) ** 2 / (pooled * (1.0 / sig.n + 1.0 / ctx.n))))


def statistic(rule: str, sig: Signature, ctx: ContextState) -> float:
    if rule == "t2":
        return t2_statistic(sig, ctx)
    if rule == "cosine":
        return cosine_distance(sig.proto, ctx.proto)
    raise ValueError(f"Unknown context rule '{rule}'")
