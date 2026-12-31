import numpy as np
import pytest

import core.lora_merge as L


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


def test_adapter_bank_product_mode_mixes_the_lora_update():
    from flwr.common import parameters_to_ndarrays
    from core.adapter_bank import AdapterBank
    from core.aggregation import make_strategy_factory
    from utils.config import load_config

    rng = np.random.default_rng(2)
    base = [rng.normal(size=(3,)).astype(np.float32)]
    old, new = _adapter(rng), _adapter(rng)
    keys = ["base.weight"] + KEYS
    agg = load_config(None, None, ["aggregation.staleness.enabled=false", "aggregation.sample_weighting=false"]).aggregation
    banks = {}
    for mode in ("factors", "product"):
        bank = AdapterBank(base + old, [0], list(range(1, 7)), make_strategy_factory(agg, 5),
                           base_alpha=0.1, adapter_alpha=0.4, initial_phase_samples=100,
                           lora_aggregation=mode, keys=keys)
        bank.update_adapter(0, new, staleness=0.0, num_examples=10, phase_samples=100)
        banks[mode] = parameters_to_ndarrays(bank.adapters[0])
    w = 0.4
    target = (1 - w) * dense(old[0], old[1]) + w * dense(new[0], new[1])
    u, s, vt = np.linalg.svd(target, full_matrices=False)
    assert np.allclose(dense(banks["product"][0], banks["product"][1]), (u[:, :2] * s[:2]) @ vt[:2], atol=1e-4)
    assert np.allclose(banks["factors"][0], (1 - w) * old[0] + w * new[0], atol=1e-6)
    assert np.allclose(banks["product"][4], banks["factors"][4], atol=1e-6)


def test_product_mixing_of_a_layer_narrower_than_r():
    """A head with 3 outputs and r = 8: the mixed product is exact (rank <= 3 < r), the factors
    keep their shapes and the unused components are zero."""
    rng = np.random.default_rng(3)
    r = 8
    mk = lambda: [rng.normal(size=(r, 5)).astype(np.float32), rng.normal(size=(3, r)).astype(np.float32)]
    old, new = mk(), mk()
    out = L.mix_lora_product(old, new, 0.3, [(0, 1)])
    assert out[0].shape == (r, 5) and out[1].shape == (3, r)
    want = 0.7 * dense(old[0], old[1]) + 0.3 * dense(new[0], new[1])
    assert np.allclose(dense(out[0], out[1]), want, atol=1e-4)
    assert np.allclose(out[1][:, 3:], 0) and np.allclose(out[0][3:], 0)
