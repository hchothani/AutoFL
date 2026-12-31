"""Step 5: vehicle system model, cost-profile cache, version staleness, clock config."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from core import sim_clock
from core.server import RSUServer
from core.sim_clock import CostProfile, SystemModel
from utils.config import ConfigError, load_config
from utils.logger import generate_run_name
from utils.peft_utils import wrap_with_lora

PROFILE = CostProfile(train_s=1e-3, forward_s=2e-4, signature_s=1e-4, device="test", key="k")


def _sys(**kw):
    base = dict(speed_spread=0.0, compute_scale=1.0, bandwidth_down_mbps=80.0, bandwidth_up_mbps=40.0, latency_s=0.01)
    base.update(kw)
    return SimpleNamespace(**base)


def _model(sys_cfg, n=4, seed=0, **kw):
    args = dict(local_epochs=3, batch_size=32, recal_batches=2, bn_recalibration=True,
                bytes_down=10_000_000, bytes_up=10_000_000, signature_bytes=672)
    args.update(kw)
    return SystemModel(sys_cfg, PROFILE, n, seed, **args)


def test_job_duration_is_compute_plus_transfers():
    m = _model(_sys())
    job = m.job(vehicle=0, phase=0, samples=1000)
    recal = min(1000, 2 * 32)
    assert job.compute_s == pytest.approx(2e-4 * recal + 1e-3 * 1000 * 3)
    assert job.down_s == pytest.approx(0.01 + 10_000_000 * 8 / 80e6)
    assert job.up_s == pytest.approx(0.01 + 10_000_000 * 8 / 40e6)
    assert job.signature_s == pytest.approx(1e-4 * 1000 + 0.01 + 672 * 8 / 40e6)
    assert job.total_s == pytest.approx(job.signature_s + job.down_s + job.compute_s + job.up_s)
    assert job.bytes_up == 10_000_000 + 672


def test_no_signature_and_no_recalibration_cost_nothing():
    job = _model(_sys(), signature_bytes=0, bn_recalibration=False).job(0, 0, 1000)
    assert job.signature_s == 0.0 and job.compute_s == pytest.approx(1e-3 * 1000 * 3)


def test_vehicle_without_data_moves_no_model():
    """A vehicle with no data in its phase sends only a 4-byte report: no download, training or upload."""
    job = _model(_sys(speed_spread=0.5)).job(vehicle=1, phase=0, samples=0, extra_signature_bytes=676)
    assert job.bytes_down == 0 and job.bytes_up == sim_clock.EMPTY_REPORT_BYTES
    assert job.down_s == job.compute_s == job.up_s == 0.0
    assert job.total_s == pytest.approx(0.01 + 4 * 8 / 40e6)


def test_slowdown_is_seeded_lognormal_and_scales_compute_only():
    a, b = _model(_sys(speed_spread=0.5), n=50, seed=7), _model(_sys(speed_spread=0.5), n=50, seed=7)
    assert np.array_equal(a.slowdown, b.slowdown)
    assert not np.array_equal(a.slowdown, _model(_sys(speed_spread=0.5), n=50, seed=8).slowdown)
    assert 0.5 < np.median(a.slowdown) < 2.0 and a.slowdown.std() > 0
    flat = _model(_sys(compute_scale=2.0))
    assert np.all(flat.slowdown == 1.0)
    j1, j2 = _model(_sys()).job(0, 0, 500), flat.job(0, 0, 500)
    assert j2.compute_s == pytest.approx(2 * j1.compute_s) and j2.down_s == pytest.approx(j1.down_s)


def test_profile_cache_is_reused_unless_fresh(tmp_path, monkeypatch):
    cfg = load_config(None, None, [])
    cfg.runtime.input_size, cfg.runtime.pretrained = 32, True
    calls = []

    def fake_profile(cfg_, model_fn, loader, device, encoder=None):
        calls.append(1)
        return CostProfile(0.5, 0.1, 0.0, "cpu", sim_clock.profile_key(cfg_, device))

    monkeypatch.setattr(sim_clock, "profile_costs", fake_profile)
    path = tmp_path / "costs.json"
    dev = torch.device("cpu")
    p1 = sim_clock.load_or_profile(cfg, None, None, dev, cache_path=path)
    p2 = sim_clock.load_or_profile(cfg, None, None, dev, cache_path=path)
    assert len(calls) == 1 and p1 == p2 and p1.key in json.loads(path.read_text())
    cfg.system.profile = "fresh"
    sim_clock.load_or_profile(cfg, None, None, dev, cache_path=path)
    assert len(calls) == 2


def test_profile_costs_measures_positive_costs_on_cpu():
    cfg = load_config(None, None, ["system.profile_batches=2", "client.batch_size=8"])
    cfg.runtime.input_size, cfg.runtime.pretrained = 16, False
    ds = torch.utils.data.TensorDataset(torch.randn(40, 16), torch.randint(0, 3, (40,)))
    loader = torch.utils.data.DataLoader(ds, batch_size=8)

    def model_fn():
        return nn.Sequential(nn.Linear(16, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))

    prof = sim_clock.profile_costs(cfg, model_fn, loader, torch.device("cpu"))
    assert prof.train_s > 0 and prof.forward_s > 0 and prof.signature_s == 0.0


# ── staleness in versions ─────────────────────────────────────────────────────

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Linear(16, 8)
        self.fc = nn.Linear(8, 3)

    def forward(self, x):
        return self.fc(torch.relu(self.f(x)))


def _server(*over):
    cfg = load_config(None, None, ["scenario.num_phases=2", "scenario.num_vehicles=4", "context.signature=trained",
                                   "context.rule=cosine", "context.threshold=0.3", *over])
    torch.manual_seed(0)
    return RSUServer(cfg, wrap_with_lora(Tiny(), cfg), 4, [1000, 1000], verbose=False)


def _res(server):
    arrays = parameters_to_ndarrays(server.adapters.compose(0))
    return FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                  num_examples=250, metrics={"loss": 1.0})


def test_staleness_counts_updates_since_dispatch():
    server = _server()
    for v in range(3):
        server.params_for_dispatch(v)
    server.handle_update(1, _res(server), 0)
    assert server.last_upload["staleness_base"] == 0
    server.handle_update(2, _res(server), 0)
    assert server.last_upload["staleness_base"] == 1
    server.handle_update(0, _res(server), 0)
    assert server.last_upload["staleness_base"] == 2
    # all three went to the default context: its adapter saw the same two earlier updates
    assert server.last_upload["staleness_adapter"] == 2
    server.params_for_dispatch(0)
    server.handle_update(0, _res(server), 0)
    assert server.last_upload["staleness_base"] == 0 and server.base_version == 4


def test_seconds_unit_uses_elapsed_and_explicit_staleness_overrides():
    server = _server("asynchronous.staleness=seconds")
    server.params_for_dispatch(0)
    server.handle_update(0, _res(server), 0, elapsed=12.5)
    assert server.last_upload["staleness_base"] == 12.5 == server.last_upload["staleness_adapter"]
    server.params_for_dispatch(1)
    with pytest.raises(ValueError, match="elapsed"):
        server.handle_update(1, _res(server), 0)
    server.params_for_dispatch(2)
    server.handle_update(2, _res(server), 0, staleness=3.0)
    assert server.last_upload["staleness_base"] == 3.0


# ── config ────────────────────────────────────────────────────────────────────

def test_clock_defaults_and_choices():
    cfg = load_config(None, None, [])
    assert cfg.asynchronous.clock == "simulated" and cfg.asynchronous.staleness == "versions"
    with pytest.raises(ConfigError, match="asynchronous.clock"):
        load_config(None, None, ["asynchronous.clock=real"])
    with pytest.raises(ConfigError, match="system.speed_spread"):
        load_config(None, None, ["system.speed_spread=-1"])


def test_run_name_marks_wall_clock_only():
    cfg = load_config(None, None, [])
    assert "wall" not in generate_run_name(cfg).split("-")
    cfg = load_config(None, None, ["asynchronous.clock=wall"])
    assert generate_run_name(cfg).split("-")[-1] == "wall"


def test_eval_schedule_merges_phase_ends_and_skips_the_last():
    from core.sim_clock import eval_schedule
    sched = eval_schedule(budget=100, eval_every=30, num_phases=4)
    assert sched == [(25.0, 0), (30.0, None), (50.0, 1), (60.0, None), (75.0, 2), (90.0, None)]
    merged = eval_schedule(budget=100, eval_every=25, num_phases=4)
    assert merged == [(25.0, 0), (50.0, 1), (75.0, 2)]   # 100 = budget: the final evaluation
    assert [p for _, p in eval_schedule(900, 10, 5) if p is not None] == [0, 1, 2, 3]
