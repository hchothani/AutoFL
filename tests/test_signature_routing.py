"""Routing on arrival with fixed-encoder signatures (context.signature=pretrained)."""

import numpy as np
import pytest
import torch
import torch.nn as nn
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from torch.utils.data import DataLoader, TensorDataset

from core.context_bank import ContextBank
from core.server import RSUServer
from core.signature import ContextState, SignatureMaker, statistic, t2_statistic
from utils.config import load_config
from utils.evaluation import Evaluator
from utils.peft_utils import wrap_with_lora

RNG = np.random.default_rng(0)
CENTERS = RNG.normal(size=(3, 16)) * 2.0


def sample(c, n=400, seed=None):
    rng = np.random.default_rng(seed)
    return CENTERS[c] + rng.normal(size=(n, 16))


MAKER = SignatureMaker({"enabled": False})


# ── statistics ────────────────────────────────────────────────────────────────

def test_t2_is_about_one_for_the_same_distribution_and_large_otherwise():
    same = [t2_statistic(MAKER(sample(0, seed=s)), ContextState.from_signature(MAKER(sample(0, seed=100 + s))))
            for s in range(20)]
    assert 0.5 < np.mean(same) < 1.5
    other = t2_statistic(MAKER(sample(1, seed=1)), ContextState.from_signature(MAKER(sample(0, seed=2))))
    assert other > 50


def test_context_state_pools_exact_statistics():
    a, b = sample(0, 100, 1), sample(0, 300, 2)
    st = ContextState.from_signature(MAKER(a))
    st.merge(MAKER(b), ema=0.9)
    allx = np.concatenate([a, b])
    assert st.n == 400
    assert np.allclose(st.s1 / st.n, allx.mean(0))
    assert np.allclose(st.s2 / st.n - (st.s1 / st.n) ** 2, allx.var(0))


def test_signature_maker_projects_when_compression_is_on():
    maker = SignatureMaker({"enabled": True, "target_dim": 8, "centering": True, "seed": 3}, feature_dim=16)
    sig = maker(sample(0, 50, 0))
    assert sig.mu.shape == (8,) and sig.var.shape == (8,) and sig.n == 50
    assert np.isclose(np.linalg.norm(sig.proto), 1.0)


@pytest.mark.parametrize("rule", ["t2", "cosine"])
def test_context_bank_merges_same_and_opens_new_contexts(rule):
    bank = ContextBank(threshold=0.2, ema=0.9, num_phases=3, rule=rule, k=4.0)
    for phase in range(3):
        for v in range(4):
            ctx, stat, new = bank.assign_signature(MAKER(sample(phase, seed=10 * phase + v)))
            assert ctx == phase
            assert new == (v == 0)
    assert len(bank) == 3
    # routing a fresh sample of phase 1 lands in context 1, without changing the bank
    assert bank.ranked(MAKER(sample(1, seed=99)))[0][0] == 1
    assert len(bank) == 3


# ── RSU: dispatch on arrival, upload into the chosen context ─────────────────

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Linear(16, 8)
        self.fc = nn.Linear(8, 3)

    def forward(self, x):
        return self.fc(torch.relu(self.f(x)))


def _server():
    cfg = load_config(None, None, ["scenario.num_phases=3", "scenario.num_vehicles=4"])
    torch.manual_seed(0)
    model = wrap_with_lora(Tiny(), cfg)
    return RSUServer(cfg, model, 4, [1000, 1000, 1000], verbose=False), model


def _upload(server, vehicle, phase, shift):
    params, ctx = None, None
    arrays = [a + shift if np.issubdtype(a.dtype, np.floating) else a
              for a in parameters_to_ndarrays(server.adapters.compose(0))]
    res = FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                 num_examples=250, metrics={"loss": 1.0})
    return server.handle_update(vehicle, res, phase, staleness=1.0)


def test_arrival_routing_warm_starts_and_initialises_new_contexts():
    server, _ = _server()
    _, c0 = server.dispatch(0, MAKER(sample(0, seed=1)))
    assert c0 == 0 and _upload(server, 0, 0, 0.0) == 0

    # phase 1 arrives: a new context, served with context 0's adapter meanwhile
    params_a, c1 = server.dispatch(1, MAKER(sample(1, seed=2)))
    assert c1 == 1 and server.warm_start == {1: 0}
    # a second phase-1 vehicle arriving before the first upload joins the same (pending) context
    params_b, c1b = server.dispatch(2, MAKER(sample(1, seed=3)))
    assert c1b == 1 and len(server.contexts) == 2
    for a, b in zip(parameters_to_ndarrays(params_a), parameters_to_ndarrays(params_b)):
        assert np.array_equal(a, b)

    # first upload initialises context 1's adapter from the upload (copy), not a mix
    _upload(server, 1, 1, 0.5)
    assert 1 in server.adapters.adapters and 1 not in server.warm_start
    snap = server.snapshot()
    assert snap.phase_to_context[1] == {1}
    assert set(snap.states) == {0, 1}


def test_upload_without_arrival_is_rejected_and_empty_vehicles_do_nothing():
    server, _ = _server()
    with pytest.raises(RuntimeError, match="without an arrival"):
        _upload(server, 3, 0, 0.0)
    before = parameters_to_ndarrays(server.adapters.base)
    server.dispatch(3, None)
    assert _upload(server, 3, 0, 1.0) == -1
    assert all(np.array_equal(a, b) for a, b in zip(before, parameters_to_ndarrays(server.adapters.base)))
    assert len(server.contexts) == 0
    # counted as an empty job, not an upload; bumps no version
    assert server.update_count == 0 and server.empty_jobs == 1 and server.base_version == 0
    assert server.last_upload == {"context": -1, "empty": True}


# ── evaluator: test vehicles routed by signature ─────────────────────────────

def test_test_vehicles_are_routed_by_signature_to_the_right_context():
    """Two contexts whose adapters (heads) each predict one fixed class; test vehicles of phase p
    must be routed to context p, so accuracy is 1.0 only if routing is right."""
    server, model = _server()
    for phase in range(2):
        server.dispatch(phase, MAKER(sample(phase, seed=phase)))
        arrays = [a.copy() for a in parameters_to_ndarrays(server.adapters.compose(0))]
        keys = list(model.state_dict().keys())
        for i, k in enumerate(keys):
            if k.endswith("fc.weight") or k.endswith("fc.base_layer.weight"):
                arrays[i] = np.zeros_like(arrays[i])
            if k.endswith("fc.bias") or k.endswith("fc.base_layer.bias"):
                b = np.zeros_like(arrays[i]); b[phase] = 10.0; arrays[i] = b
        res = FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                     num_examples=1000, metrics={"loss": 1.0})
        server.handle_update(phase, res, phase, staleness=0.0)
        # context 0 was initialised from the model, so overwrite it fully for the test
        if phase == 0:
            server.adapters.adapters[0] = ndarrays_to_parameters(server.adapters.split(arrays)[1])

    loaders = []
    for phase in range(2):
        x = torch.tensor(sample(phase, 400, seed=50 + phase), dtype=torch.float32)
        loaders.append(DataLoader(TensorDataset(x, torch.full((400,), phase)), batch_size=64))
    cfg = {"routing": "both", "primary": "routed", "vehicle_size": 100, "batch_size": 64, "seed": 0}
    ev = Evaluator(model, loaders, torch.device("cpu"), cfg,
                   signature_fn=lambda imgs: MAKER(imgs.cpu().double().numpy()))
    res = ev.evaluate(server.snapshot())
    routed = res["routed"][1]
    assert routed["accuracy"] == 1.0 and routed["hit_rate"] == 1.0 and routed["strict_hit_rate"] == 1.0
    assert res["oracle"][1]["accuracy"] == 1.0
    assert {r["routed"] for r in ev.last_routing if r["phase"] == 1} == {1}

    # Context 0 now also holds most of phase 1's uploads: routing phase 1 to context 1 is still a
    # hit (phase 1 was trained into it) but not a strict hit (it is not phase 1's dominant context)
    snap = server.snapshot()
    snap.phase_to_context[1] = {0, 1}
    snap.assignment_counts[(0, 1)] = 100
    routed = ev.evaluate(snap)["routed"][1]
    assert routed["hit_rate"] == 1.0 and routed["strict_hit_rate"] == pytest.approx(0.5)
    assert {r["strict_hit"] for r in ev.last_routing if r["phase"] == 1} == {0}
