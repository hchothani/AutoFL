"""Seeding: same seed -> identical data splits; different seed -> different splits."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import TensorDataset, random_split  # noqa: E402

from utils.data_loader import partition_iid, partition_niid  # noqa: E402
from utils.seeding import derive_seed, seed_everything  # noqa: E402


def _dataset(n=1000, classes=10):
    g = torch.Generator().manual_seed(0)
    return TensorDataset(torch.randn(n, 3, generator=g), torch.arange(n) % classes)


def _indices(subsets):
    return [list(s.indices) for s in subsets]


def test_iid_split_is_seeded_and_matches_previous_fixed_seed():
    ds = _dataset()
    assert _indices(partition_iid(ds, 5, 42)) == _indices(partition_iid(ds, 5, 42))
    assert _indices(partition_iid(ds, 5, 42)) != _indices(partition_iid(ds, 5, 43))
    # seed=42 reproduces the split the code produced before seeding was configurable
    old = random_split(ds, [200] * 5, generator=torch.Generator().manual_seed(42))
    assert _indices(partition_iid(ds, 5, 42)) == _indices(old)


def test_niid_split_is_seeded_and_ignores_global_rng():
    ds = _dataset()
    classes = list(range(10))
    np.random.seed(0)
    a = _indices(partition_niid(ds, 5, classes, 0.5, seed=7))
    np.random.seed(123)  # global NumPy state must not matter any more
    b = _indices(partition_niid(ds, 5, classes, 0.5, seed=7))
    c = _indices(partition_niid(ds, 5, classes, 0.5, seed=8))
    assert a == b and a != c
    assert sorted(i for part in a for i in part) == list(range(len(ds)))  # a partition: every sample once


def test_derive_seed_is_stable_and_distinct():
    assert derive_seed(42, 1000) == derive_seed(42, 1000)
    assert len({derive_seed(42, w) for w in range(1000, 1010)}) == 10
    assert derive_seed(42, 1, 0) != derive_seed(42, 0, 1)


def test_seed_everything_makes_model_init_reproducible():
    seed_everything(5)
    a = torch.nn.Linear(4, 4).weight.detach().clone()
    seed_everything(5)
    b = torch.nn.Linear(4, 4).weight.detach().clone()
    seed_everything(6)
    c = torch.nn.Linear(4, 4).weight.detach().clone()
    assert torch.equal(a, b) and not torch.equal(a, c)
