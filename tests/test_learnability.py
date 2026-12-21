import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("flwr")

spec = importlib.util.spec_from_file_location("learnability", Path(__file__).resolve().parents[1] / "scripts/learnability.py")
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


def _adapter(rng, r=2):
    # conv LoRA (A: r x in x k x k, B: out x r x 1 x 1), linear LoRA, and a plain head weight
    return [rng.normal(size=(r, 3, 3, 3)).astype(np.float32), rng.normal(size=(4, r, 1, 1)).astype(np.float32),
            rng.normal(size=(r, 5)).astype(np.float32), rng.normal(size=(6, r)).astype(np.float32),
            rng.normal(size=(6, 5)).astype(np.float32), np.array(7, dtype=np.int64)]


KEYS = ["c.lora_A.default.weight", "c.lora_B.default.weight", "l.lora_A.default.weight",
        "l.lora_B.default.weight", "head.weight", "bn.num_batches_tracked"]


def dense(a, b):
    r = a.shape[0]
    return b.reshape(b.shape[0], r) @ a.reshape(r, -1)


def test_lora_pairs_found():
    assert L.lora_pairs(KEYS) == [(0, 1), (2, 3)]


@pytest.mark.parametrize("w", [0.0, 1.0])
def test_product_mixing_is_exact_at_the_endpoints(w):
    rng = np.random.default_rng(0)
    old, new = _adapter(rng), _adapter(rng)
    out = L.mix_lora_product(old, new, w, L.lora_pairs(KEYS))
    ref = old if w == 0 else new
    for ia, ib in [(0, 1), (2, 3)]:
        assert np.allclose(dense(out[ia], out[ib]), dense(ref[ia], ref[ib]), atol=1e-4)
        assert out[ia].shape == ref[ia].shape and out[ib].shape == ref[ib].shape
    assert np.allclose(out[4], ref[4]) and out[5] == new[5]


def test_product_mixing_is_best_rank_r_of_the_mixed_update():
    rng = np.random.default_rng(1)
    old, new = _adapter(rng), _adapter(rng)
    w = 0.3
    out = L.mix_lora_product(old, new, w, L.lora_pairs(KEYS))
    target = (1 - w) * dense(old[0], old[1]) + w * dense(new[0], new[1])
    u, s, vt = np.linalg.svd(target, full_matrices=False)
    best = (u[:, :2] * s[:2]) @ vt[:2]
    assert np.allclose(dense(out[0], out[1]), best, atol=1e-4)
    assert np.allclose(out[4], (1 - w) * old[4] + w * new[4])
