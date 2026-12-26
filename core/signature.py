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

Label-aware mode (context.label_aware.enabled, optional, off by default; step 7b)
    The vehicle also sends per-class statistics (n, mean, variance per class it holds, at least
    min_class_count images): it reveals which classes it holds, a disclosure beyond plain FL
    (comparable to class prototypes in FedProto). The RSU keeps per-class statistics per context.
    classcond_t2   t^2 between the vehicle's mean and the context's class means MIXED IN THE
                   VEHICLE'S CLASS PROPORTIONS (shared classes only; no shared class = novel). A
                   different class mix of the same context cancels; a new condition shifts every
                   class and adds up; new classes share nothing.
    mixture_score  routing of an unlabeled test vehicle: how well the context's class means, mixed
                   in the best proportions, explain the vehicle's mean (no labels needed).
    pair_t2        two contexts sharing classes, for consolidation (merge if <= k).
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
    classes: Optional[Dict[int, "Signature"]] = None    # label-aware mode: class -> statistics

    def digest(self) -> int:
        """Content hash: identical data gives an identical signature (counted once per context)."""
        return hash((self.n, self.mu.tobytes(), self.var.tobytes()))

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

    def __call__(self, X: np.ndarray, y: Optional[np.ndarray] = None, min_class_count: int = 5) -> Signature:
        """y (labels) given: also per-class statistics (label-aware mode)."""
        X = np.asarray(X, dtype=np.float64)
        Z = X @ self.W.T if self.W is not None else X
        classes = None
        if y is not None:
            y = np.asarray(y)
            classes = {int(c): Signature(n=int((y == c).sum()), mu=Z[y == c].mean(0), var=Z[y == c].var(0),
                                         proto=np.zeros(0))
                       for c in np.unique(y) if (y == c).sum() >= min_class_count}
        return Signature(
            n=int(len(X)),
            mu=Z.mean(0),
            var=Z.var(0),
            proto=finalize_prototype(X.mean(0), self.comp_cfg, self.normalize).astype(np.float64),
            classes=classes,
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
    # label-aware mode: class -> [n, sum x, sum x^2], each distinct signature counted once
    classes: Optional[Dict[int, list]] = None
    seen: Optional[set] = None

    @classmethod
    def from_signature(cls, sig: Signature) -> "ContextState":
        st = cls(n=float(sig.n), s1=sig.mu * sig.n, s2=(sig.var + sig.mu ** 2) * sig.n, proto=sig.proto.copy())
        st.add_classes(sig)
        return st

    def add_classes(self, sig: Signature) -> None:
        if sig.classes is None:
            return
        if self.classes is None:
            self.classes, self.seen = {}, set()
        d = sig.digest()
        if d in self.seen:          # the same data arriving again (a returning vehicle): count once
            return
        self.seen.add(d)
        for c, cs in sig.classes.items():
            acc = self.classes.setdefault(c, [0.0, 0.0, 0.0])
            acc[0] += cs.n
            acc[1] = acc[1] + cs.mu * cs.n
            acc[2] = acc[2] + (cs.var + cs.mu ** 2) * cs.n

    def absorb(self, other: "ContextState") -> None:
        """Consolidation: other's statistics join this context."""
        self.n += other.n
        self.s1 = self.s1 + other.s1
        self.s2 = self.s2 + other.s2
        if other.classes:
            if self.classes is None:
                self.classes, self.seen = {}, set()
            for c, (n, s1, s2) in other.classes.items():
                acc = self.classes.setdefault(c, [0.0, 0.0, 0.0])
                acc[0] += n
                acc[1] = acc[1] + s1
                acc[2] = acc[2] + s2
            self.seen |= other.seen or set()

    def merge(self, sig: Signature, ema: float, normalize: bool = True) -> None:
        self.n += sig.n
        self.s1 = self.s1 + sig.mu * sig.n
        self.s2 = self.s2 + (sig.var + sig.mu ** 2) * sig.n
        p = ema * self.proto + (1.0 - ema) * sig.proto
        norm = np.linalg.norm(p)
        self.proto = p / norm if normalize and norm > 1e-12 else p

    def copy(self) -> "ContextState":
        classes = None if self.classes is None else {c: [a[0], a[1].copy(), a[2].copy()] for c, a in self.classes.items()}
        return ContextState(self.n, self.s1.copy(), self.s2.copy(), self.proto.copy(), classes,
                            None if self.seen is None else set(self.seen))

    def class_stats(self, c: int):
        n, s1, s2 = self.classes[c]
        mu = s1 / n
        return n, mu, np.maximum(s2 / n - mu ** 2, 0.0)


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


# ──────────────────────────────────────────────────────────────────────────────
# Label-aware statistics (context.label_aware)
# ──────────────────────────────────────────────────────────────────────────────

def _mixed_t2(classes, ctx: ContextState) -> float:
    """classes: {c: (n, mu, var)} of one side; ctx: the other. t^2 between that side's mean over the
    shared classes and ctx's class means mixed in that side's class proportions."""
    shared = [c for c in classes if ctx.classes and c in ctx.classes]
    if not shared:
        return float("inf")
    n = np.array([classes[c][0] for c in shared], dtype=float)
    p = n / n.sum()
    other = [ctx.class_stats(c) for c in shared]
    mu_a = sum(pc * classes[c][1] for pc, c in zip(p, shared))
    mu_b = sum(pc * o[1] for pc, o in zip(p, other))
    var = (sum(pc * classes[c][2] for pc, c in zip(p, shared)) + sum(pc * o[2] for pc, o in zip(p, other))) / 2
    se = 1.0 / n.sum() + sum(pc ** 2 / o[0] for pc, o in zip(p, other))
    return float(np.mean((mu_a - mu_b) ** 2 / ((var + 1e-12) * se)))


def classcond_t2(sig: Signature, ctx: ContextState) -> float:
    """Vehicle vs context, label-aware (inf when they share no class or either has no classes)."""
    if not sig.classes:
        return float("inf")
    return _mixed_t2({c: (s.n, s.mu, s.var) for c, s in sig.classes.items()}, ctx)


def pair_t2(a: ContextState, b: ContextState) -> float:
    """Two contexts, label-aware: the smaller one's classes against the larger (consolidation)."""
    small, big = (a, b) if a.n <= b.n else (b, a)
    if not small.classes:
        return float("inf")
    return _mixed_t2({c: small.class_stats(c) for c in small.classes}, big)


def _simplex_fit(target: np.ndarray, A: np.ndarray, w_dim: np.ndarray, iters: int = 200) -> np.ndarray:
    """argmin over w on the simplex of sum_d w_dim_d (target_d - (w @ A)_d)^2 (projected gradient)."""
    m = len(A)
    if m == 1:
        return A[0]
    w = np.full(m, 1.0 / m)
    G = (A * w_dim) @ A.T
    b = (A * w_dim) @ target
    step = 1.0 / (np.linalg.norm(G, 2) + 1e-12)
    for _ in range(iters):
        w = w - step * (G @ w - b)
        u = np.sort(w)[::-1]
        css = np.cumsum(u) - 1
        r = np.nonzero(u - css / (np.arange(m) + 1) > 0)[0][-1]
        w = np.maximum(w - css[r] / (r + 1), 0)
    return w @ A


def mixture_score(sig: Signature, ctx: ContextState, min_class_count: int = 5) -> float:
    """Unlabeled vehicle: distance (in standard deviations) between its mean and the best mixture of
    the context's class means. inf when the context has no class statistics."""
    if not ctx.classes:
        return float("inf")
    classes = [c for c, a in ctx.classes.items() if a[0] >= min_class_count]
    if not classes:
        return float("inf")
    A = np.stack([ctx.class_stats(c)[1] for c in classes])
    w = 1.0 / (sig.var + 1e-12)
    fit = _simplex_fit(sig.mu, A, w)
    return float(np.mean((sig.mu - fit) ** 2 * w))
