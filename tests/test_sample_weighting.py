"""Async sample weighting (aggregation.sample_weight_norm): what an upload's data amount is divided by.

relative (default): the mean data per vehicle in the phase -> an average vehicle gets weight 1 and the
    mixing rate is FedAsync's per-upload step whatever the pool size.
phase_total (before the async/sync diagnostic): all of the phase's data -> the step shrinks as 1/pool.
"""

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from algorithms.async_fl.async_strategy import AsynchronousStrategy
from core.server import RSUServer
from utils.config import ConfigError, load_config
from utils.logger import generate_run_name
from utils.peft_utils import wrap_with_lora

from tests.test_signature_routing import MAKER, Tiny, sample

TOTALS = [1000, 600, 800]


def _server(num_vehicles, *overrides, phase_vehicles=None):
    cfg = load_config(None, None, ["scenario.num_phases=3", f"scenario.num_vehicles={num_vehicles}",
                                   "aggregation.staleness.enabled=false", *overrides])
    torch.manual_seed(0)
    model = wrap_with_lora(Tiny(), cfg)
    return RSUServer(cfg, model, num_vehicles, TOTALS, verbose=False, phase_vehicles=phase_vehicles)


def _float(arrays):
    return [a for a in arrays if np.issubdtype(a.dtype, np.floating)]


def _upload_shift(server, n, shift=1.0):
    """Moves base and adapter of context 0 by one upload of n samples shifted by `shift`; returns the
    fraction of the way the base moved toward the upload."""
    server.dispatch(0, MAKER(sample(0, seed=0)))
    base0 = _float(parameters_to_ndarrays(server.adapters.base))
    arrays = [a + shift if np.issubdtype(a.dtype, np.floating) else a
              for a in parameters_to_ndarrays(server.adapters.compose(0))]
    res = FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                 num_examples=n, metrics={"loss": 1.0})
    server.handle_update(0, res, 0)
    new = _float(parameters_to_ndarrays(server.adapters.base))
    return float(np.mean((new[0] - base0[0]) / shift))


def test_default_is_relative():
    assert load_config(None, None, []).aggregation.sample_weight_norm == "relative"


def test_reference_per_phase():
    rel = _server(4, phase_vehicles=[4, 2, 4])
    assert rel.sample_reference == [250.0, 300.0, 200.0]
    # no per-phase counts given: every vehicle is assumed to have data
    assert _server(4).sample_reference == [250.0, 150.0, 200.0]
    assert _server(4, "aggregation.sample_weight_norm=phase_total").sample_reference == TOTALS


def test_relative_step_does_not_shrink_with_pool_size():
    # an average vehicle (n = mean) moves the base by exactly the mixing rate, for 4 or 20 vehicles
    for v in (4, 20):
        s = _server(v, "base.mixing_alpha=0.3")
        assert _upload_shift(s, TOTALS[0] // v) == pytest.approx(0.3, abs=1e-5)
    # phase_total: the same average vehicle moves it by rate / pool size
    for v in (4, 20):
        s = _server(v, "base.mixing_alpha=0.3", "aggregation.sample_weight_norm=phase_total")
        assert _upload_shift(s, TOTALS[0] // v) == pytest.approx(0.3 / v, abs=1e-5)


def test_relative_equals_phase_total_at_rate_times_pool():
    # relative at rate a == phase_total at rate a * V (the only difference is the constant V)
    rel = _upload_shift(_server(4, "base.mixing_alpha=0.2"), 130)
    tot = _upload_shift(_server(4, "base.mixing_alpha=0.8", "aggregation.sample_weight_norm=phase_total"), 130)
    assert rel == pytest.approx(tot, abs=1e-6)


def test_weight_capped_at_one():
    # a vehicle with 3x the mean data at rate 0.5 would get 1.5: take the upload as is, never overshoot
    assert _upload_shift(_server(4, "base.mixing_alpha=0.5"), 750) == pytest.approx(1.0, abs=1e-5)
    s = AsynchronousStrategy(total_samples=100, fedasync_mixing_alpha=0.9, use_staleness=False)
    assert s.fedasync_weight(0.0, 300) == 1.0
    assert s.fedasync_weight(0.0, 50) == pytest.approx(0.45)


def test_sync_rounds_ignore_the_norm():
    # a sync round is a sample-weighted mean: the reference cancels out
    out = []
    for norm in ("relative", "phase_total"):
        s = _server(4, "mode=sync", f"aggregation.sample_weight_norm={norm}")
        for v in (0, 1):
            s.dispatch(v, MAKER(sample(0, seed=v)))
        ups = []
        for v, (shift, n) in enumerate([(1.0, 100), (3.0, 300)]):
            arrays = [a + shift if np.issubdtype(a.dtype, np.floating) else a
                      for a in parameters_to_ndarrays(s.adapters.compose(0))]
            ups.append((v, FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                                  num_examples=n, metrics={"loss": 1.0}), 0, 0))
        s.aggregate_round(ups)
        out.append(_float(parameters_to_ndarrays(s.adapters.base)))
    for a, b in zip(*out):
        assert np.array_equal(a, b)


def test_config_choices_and_run_name():
    with pytest.raises(ConfigError, match="sample_weight_norm"):
        load_config(None, None, ["aggregation.sample_weight_norm=pool"])
    cfg = load_config(None, None, ["aggregation.sample_weight_norm=phase_total"])
    assert "sw_phase_total" in generate_run_name(cfg)
    assert "sw_phase_total" not in generate_run_name(load_config(None, None, []))
