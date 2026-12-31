"""Step 8: synchronous rounds of the full method (RSUServer.aggregate_round, AdapterBank means,
config). The round loop itself (runners/simulation.py) is exercised by the GPU runs."""

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from core.server import RSUServer
from utils.config import ConfigError, load_config
from utils.logger import generate_run_name
from utils.peft_utils import wrap_with_lora

from tests.test_signature_routing import MAKER, Tiny, sample


def _server(*overrides):
    cfg = load_config(None, None, ["scenario.num_phases=3", "scenario.num_vehicles=6", "mode=sync", *overrides])
    torch.manual_seed(0)
    model = wrap_with_lora(Tiny(), cfg)
    return RSUServer(cfg, model, 6, [1000, 1000, 1000], verbose=False)


def _res(server, shift, n, ctx=0):
    """An upload: the composed model of `ctx` with every floating array shifted by `shift`."""
    arrays = [a + shift if np.issubdtype(a.dtype, np.floating) else a
              for a in parameters_to_ndarrays(server.adapters.compose(ctx))]
    return FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                  num_examples=n, metrics={"loss": 1.0})


def _float(arrays):
    return [a for a in arrays if np.issubdtype(a.dtype, np.floating)]


def test_round_averages_base_and_per_context_adapters():
    server = _server()
    base0 = _float(parameters_to_ndarrays(server.adapters.base))
    ad0 = _float(parameters_to_ndarrays(server.adapters.adapters[0]))
    # vehicles 0, 1 -> context 0 (same distribution); vehicle 2 -> a new context
    ctxs = [server.dispatch(v, MAKER(sample(c, seed=v)))[1] for v, c in [(0, 0), (1, 0), (2, 1)]]
    assert ctxs[0] == ctxs[1] == 0 and ctxs[2] == 1
    ups = [(0, _res(server, 1.0, 100), 0, 0), (1, _res(server, 2.0, 300), 0, 0), (2, _res(server, 4.0, 200), 1, 1)]
    recs = server.aggregate_round(ups)
    assert [r["context"] for r in recs] == [0, 0, 1]
    assert all(r["staleness_base"] == 0.0 and r["staleness_adapter"] == 0.0 for r in recs)
    # base: sample-weighted mean of all three (shifts 1, 2, 4 with weights 100, 300, 200)
    want = (100 * 1 + 300 * 2 + 200 * 4) / 600
    for new, old in zip(_float(parameters_to_ndarrays(server.adapters.base)), base0):
        assert np.allclose(new, old + want, atol=1e-5)
    # adapter 0: mean of vehicles 0 and 1 only; adapter 1: vehicle 2's adapter
    for new, old in zip(_float(parameters_to_ndarrays(server.adapters.adapters[0])), ad0):
        assert np.allclose(new, old + (100 * 1 + 300 * 2) / 400, atol=1e-5)
    for new, old in zip(_float(parameters_to_ndarrays(server.adapters.adapters[1])), ad0):
        assert np.allclose(new, old + 4.0, atol=1e-5)
    assert server.update_count == 3 and server.base_version == 1
    assert server.adapter_version == {0: 1, 1: 1}
    assert not server.in_flight and not server.dispatch_version


def test_unweighted_round_and_untouched_contexts():
    server = _server("aggregation.sample_weighting=false")
    server.dispatch(0, MAKER(sample(0, seed=0)))
    server.dispatch(1, MAKER(sample(1, seed=1)))
    server.aggregate_round([(0, _res(server, 0.0, 1), 0, 0), (1, _res(server, 0.0, 1), 0, 0)])
    ad1 = parameters_to_ndarrays(server.adapters.adapters[1])
    base0 = _float(parameters_to_ndarrays(server.adapters.base))
    # second round: only context 0 takes part; equal weights despite different sizes
    server.dispatch(2, MAKER(sample(0, seed=2)))
    server.dispatch(3, MAKER(sample(0, seed=3)))
    server.aggregate_round([(2, _res(server, 1.0, 10), 0, 0), (3, _res(server, 3.0, 1000), 0, 0)])
    for new, old in zip(_float(parameters_to_ndarrays(server.adapters.base)), base0):
        assert np.allclose(new, old + 2.0, atol=1e-5)
    assert all(np.array_equal(a, b) for a, b in zip(ad1, parameters_to_ndarrays(server.adapters.adapters[1])))


def test_empty_vehicles_are_left_out_and_an_all_empty_round_changes_nothing():
    server = _server()
    before = parameters_to_ndarrays(server.adapters.base)
    server.dispatch(0, None)
    server.dispatch(1, None)
    empty = FitRes(status=Status(code=Code.OK, message="no data"), parameters=server.adapters.compose(0),
                   num_examples=0, metrics={})
    recs = server.aggregate_round([(0, empty, 0, 0), (1, empty, 0, 0)])
    assert recs == [{"context": -1, "empty": True}] * 2
    assert server.update_count == 0 and server.empty_jobs == 2 and server.base_version == 0
    assert all(np.array_equal(a, b) for a, b in zip(before, parameters_to_ndarrays(server.adapters.base)))
    # mixed round: the empty vehicle does not dilute the mean
    server.dispatch(2, None)
    server.dispatch(3, MAKER(sample(0, seed=3)))
    server.aggregate_round([(2, empty, 0, 0), (3, _res(server, 2.0, 50), 0, 0)])
    for new, old in zip(_float(parameters_to_ndarrays(server.adapters.base)), _float(before)):
        assert np.allclose(new, old + 2.0, atol=1e-5)
    assert server.update_count == 1 and server.empty_jobs == 3


def test_round_without_adapters_is_plain_fedavg():
    server = _server("context.enabled=false", "adapters.enabled=false", "adapters.lora.enabled=false")
    assert not server.adapters.has_adapters
    base0 = _float(parameters_to_ndarrays(server.adapters.base))
    for v in range(3):
        server.dispatch(v, MAKER(sample(v, seed=v)))
    server.aggregate_round([(v, _res(server, float(v), 100), 0, 0) for v in range(3)])
    for new, old in zip(_float(parameters_to_ndarrays(server.adapters.base)), base0):
        assert np.allclose(new, old + 1.0, atol=1e-5)


def test_weighted_mean_is_exact_and_product_mode_mixes_lora_products():
    server = _server()
    bank = server.adapters
    rng = np.random.default_rng(0)
    xs = [[rng.normal(size=(4, 3)).astype(np.float32), np.array(7, dtype=np.int64)] for _ in range(4)]
    w = [1.0, 2.0, 3.0, 4.0]
    m = bank.weighted_mean(xs, w)
    assert np.allclose(m[0], np.average([x[0] for x in xs], axis=0, weights=w), atol=1e-6)
    assert m[1] == 7
    # product mode: the merged pair's product equals the weighted mean of products when rank allows
    pbank = _server("adapters.lora.aggregation=product").adapters
    assert pbank.lora_pairs
    ad = parameters_to_ndarrays(pbank.adapters[0])
    # a pair whose B has at least r rows (product re-factoring needs rank r to fit)
    ia, ib = next((a, b) for a, b in pbank.lora_pairs if ad[b].shape[0] >= ad[a].shape[0])
    ups = []
    for s in (1.0, 2.0):
        a = [x.copy() for x in ad]
        a[ia] = rng.normal(size=a[ia].shape).astype(np.float32)
        a[ib] = rng.normal(size=a[ib].shape).astype(np.float32)
        ups.append(a)
    out = pbank.weighted_mean(ups, [1.0, 3.0], lora_product=True)
    r = ad[ia].shape[0]
    prod = lambda x: x[ib].reshape(-1, r) @ x[ia].reshape(r, -1)
    want = 0.25 * prod(ups[0]) + 0.75 * prod(ups[1])
    got = prod(out)
    # rank-r truncation of a rank-2r sum: the best rank-r approximation, close but not exact
    assert np.linalg.norm(got - want) <= np.linalg.norm(want)


# ── config ───────────────────────────────────────────────────────────────────

def test_sync_config_and_presets():
    cfg = load_config(None, None, None, ["sync"])
    assert cfg.mode == "sync" and cfg.context.enabled and cfg.adapters.enabled
    la = load_config(None, None, None, ["sync", "label_aware"])
    assert la.mode == "sync" and la.context.label_aware.enabled
    nc = load_config(None, None, None, ["sync", "no_context"])
    assert nc.mode == "sync" and not nc.context.enabled
    assert "sync" in generate_run_name(cfg) and "pre_sync" in generate_run_name(cfg)
    with pytest.raises(ConfigError, match="simulated clock only"):
        load_config(None, None, ["mode=sync", "asynchronous.clock=wall"])
    with pytest.raises(ConfigError, match="asynchronous.budget"):
        load_config(None, None, ["synchronous.num_rounds=5"])
