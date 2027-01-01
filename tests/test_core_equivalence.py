"""
Proof that the core/ refactor did not change the method.

The same synthetic stream of vehicle uploads (new contexts, merges, missing prototypes, phase
changes, varying staleness and sample counts) is fed to
  * the VERBATIM pre-refactor aggregation/dispatch code (tests/reference/legacy_rsu.py), and
  * core.server.RSUServer,
and the full RSU state (shared base, every adapter, every bank prototype, vehicle->context memory,
phase->context sets, update count) plus every dispatched model must be bit-identical after
every single upload.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("ray")
import torch.nn as nn  # noqa: E402
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays  # noqa: E402

from core.server import RSUServer  # noqa: E402
from tests.reference import legacy_rsu  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.peft_utils import wrap_with_lora  # noqa: E402

NUM_VEHICLES, NUM_PHASES, NUM_UPDATES, PROTO_DIM = 5, 3, 80, 16


class TinyBNNet(nn.Module):
    """Conv + BatchNorm + linear head: exercises norm-layer partitioning without LoRA."""

    def __init__(self, num_classes=6):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x):
        return self.fc(self.pool(torch.relu(self.bn(self.conv(x)))).flatten(1))


class TinyLoraNet(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.fc1 = nn.Linear(4, 8)
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x):
        h = torch.relu(self.conv(x)).mean(dim=(2, 3))
        return self.fc(torch.relu(self.fc1(h)))


def make_cfg(overrides):
    # The pre-refactor code is the legacy upload-time path: trained-model prototypes, cosine rule.
    # ... and the weighting of the time: an upload's share of the whole phase's data.
    legacy = ["context.signature=trained", "context.rule=cosine", "context.prototype.compression.enabled=false",
              "aggregation.sample_weight_norm=phase_total"]
    cfg = load_config(None, None, [f"scenario.num_phases={NUM_PHASES}", f"scenario.num_vehicles={NUM_VEHICLES}",
                                   *legacy, *overrides])
    return cfg


def make_model(kind, cfg):
    torch.manual_seed(0)
    if kind == "bn":
        return TinyBNNet()
    return wrap_with_lora(TinyLoraNet(), cfg)


def upload_stream(init_arrays, seed):
    """Synthetic uploads. Prototype directions cluster by phase (plus noise) so the bank sees
    clear new contexts, near-threshold merges and occasional prototype-less uploads."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(NUM_PHASES, PROTO_DIM)).astype(np.float32)
    phase_samples = [int(rng.integers(500, 2000)) for _ in range(NUM_PHASES)]
    stream = []
    for u in range(NUM_UPDATES):
        phase = min(u * NUM_PHASES // NUM_UPDATES, NUM_PHASES - 1)
        vehicle = int(rng.integers(NUM_VEHICLES))
        arrays = [(a + rng.normal(scale=0.05, size=a.shape)).astype(a.dtype) if np.issubdtype(a.dtype, np.floating)
                  else a.copy() for a in init_arrays]
        proto = None
        if rng.random() > 0.1:
            proto = (centers[phase] + rng.normal(scale=float(rng.choice([0.05, 0.4, 1.0])), size=PROTO_DIM)).astype(np.float32)
        stream.append(dict(
            vehicle=vehicle, phase=phase, arrays=arrays, proto=proto,
            num_examples=int(rng.integers(50, 400)), start=float(rng.uniform(0, 1000)),
            staleness=float(rng.uniform(0, 30)),
            dispatch_probe=int(rng.integers(NUM_VEHICLES)),
        ))
    return stream, phase_samples


def fit_res_for(up):
    metrics = {"loss": 1.0, "start_timestamp": up["start"], "client_id": str(up["vehicle"])}
    if up["proto"] is not None:
        metrics["prototype"] = json.dumps(up["proto"].tolist())
    return FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(up["arrays"]),
                  num_examples=up["num_examples"], metrics=metrics)


def assert_same_arrays(a, b, what):
    assert len(a) == len(b), what
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.dtype == y.dtype and np.array_equal(x, y), f"{what}[{i}] differs"


def assert_same_state(legacy_state, server):
    snap = server.snapshot()
    assert_same_arrays(legacy_state["base"], snap.base, "base")
    assert legacy_state["adapters"].keys() == snap.adapters.keys()
    for c in snap.adapters:
        assert_same_arrays(legacy_state["adapters"][c], snap.adapters[c], f"adapter {c}")
    assert legacy_state["prototypes"].keys() == snap.prototypes.keys()
    for c in snap.prototypes:
        assert np.array_equal(legacy_state["prototypes"][c], snap.prototypes[c]), f"prototype {c}"
    assert legacy_state["assignments"] == server.vehicle_context
    assert legacy_state["phase_to_context"] == snap.phase_to_context
    assert legacy_state["update_count"] == server.update_count


CONFIGS = [
    ("lora", []),
    ("lora", ["context.threshold=0.05"]),                      # many contexts
    ("lora", ["context.threshold=1.5"]),                       # everything merges into context 0
    ("lora", ["aggregation.strategy=asyncfeded"]),
    ("lora", ["aggregation.strategy=unweighted"]),
    ("lora", ["aggregation.staleness.enabled=false", "aggregation.sample_weighting=false",
              "base.mixing_alpha=0.3", "adapters.mixing_alpha=0.6", "context.prototype.ema=0.5"]),
    ("bn", []),
    ("bn", ["adapters.lora.enabled=false", "context.threshold=0.2"]),
]


@pytest.mark.parametrize("kind, overrides", CONFIGS, ids=[f"{k}-{'_'.join(o) or 'default'}" for k, o in CONFIGS])
def test_rsu_server_matches_pre_refactor_code(kind, overrides):
    cfg = make_cfg(["context.threshold=0.3", *overrides])
    model = make_model(kind, cfg)
    init_arrays = [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]
    stream, phase_samples = upload_stream(init_arrays, seed=len(overrides) + (7 if kind == "bn" else 0))

    fake_loaders = [[SimpleNamespace(dataset=range(phase_samples[p] // NUM_VEHICLES)) for p in range(NUM_PHASES)]
                    for _ in range(NUM_VEHICLES)]
    phase_total = [sum(len(l[p].dataset) for l in fake_loaders) for p in range(NUM_PHASES)]

    aggregate, initial_params, handoff_params, legacy_state = legacy_rsu.build_legacy(
        cfg, lambda: model, fake_loaders, torch.device("cpu"))
    server = RSUServer(cfg, model, NUM_VEHICLES, phase_total, verbose=False)

    assert_same_arrays(parameters_to_ndarrays(initial_params()), parameters_to_ndarrays(server.params_for_dispatch(0)),
                       "initial dispatch")
    assert_same_state(legacy_state(), server)

    for up in stream:
        fit_res = fit_res_for(up)
        legacy_rsu.time.now = up["start"] + up["staleness"]
        aggregate(up["vehicle"], fit_res, up["phase"])
        server.handle_update(up["vehicle"], fit_res, up["phase"], staleness=legacy_rsu.time.now - up["start"])

        assert_same_state(legacy_state(), server)
        v = up["dispatch_probe"]
        assert_same_arrays(parameters_to_ndarrays(handoff_params(v)), parameters_to_ndarrays(server.params_for_dispatch(v)),
                           f"dispatch for vehicle {v}")

    # the scenario actually exercised the interesting paths
    n_ctx = server.num_contexts
    if "context.threshold=1.5" in overrides:
        assert n_ctx == 1
    else:
        assert n_ctx >= NUM_PHASES


def test_assignment_matrix_counts_uploads_per_context_and_phase():
    from core.context_bank import ContextBank

    bank = ContextBank(threshold=0.3, ema=0.9, num_phases=2)
    a, b = np.eye(4, dtype=np.float32)[0], np.eye(4, dtype=np.float32)[1]
    for proto, phase in [(a, 0), (a, 0), (b, 1), (a, 1)]:
        ctx, _, _ = bank.assign(proto)
        bank.record(ctx, phase)
    contexts, mat = bank.assignment_matrix()
    assert contexts == [0, 1]
    assert mat.tolist() == [[2, 1], [0, 1]]
    assert bank.route(b) == 1 and len(bank) == 2  # route never opens contexts


def test_upload_distance_stats_separate_merges_from_new_contexts():
    from core.context_bank import ContextBank

    bank = ContextBank(threshold=0.3, ema=0.9, num_phases=1)
    a, b = np.eye(3, dtype=np.float32)[0], np.eye(3, dtype=np.float32)[1]
    for proto in (a, a + 0.1 * b, b):
        ctx, dist, new = bank.assign(proto)
        bank.record(ctx, 0, dist, new)
    stats = bank.upload_distance_stats()
    assert 0 < stats["upload_stat_merged_mean"] < 0.3 and stats["upload_stat_opened_mean"] > 0.3
    assert [new for *_, new in bank.upload_log] == [True, False, True]


def test_local_train_norm_mode_freezes_running_stats():
    from core.training import local_train
    data = [(torch.randn(8, 3, 8, 8) + 3.0, torch.randint(0, 6, (8,))) for _ in range(3)]
    for mode, should_change in (("frozen", False), ("train", True)):
        torch.manual_seed(0)
        model = TinyBNNet()
        before = model.bn.running_mean.clone()
        w_before = model.bn.weight.detach().clone()
        local_train(model, data, 1, {"name": "sgd", "lr": 0.1}, torch.device("cpu"), mode)
        assert (not torch.equal(before, model.bn.running_mean)) == should_change, mode
        assert not torch.equal(w_before, model.bn.weight.detach()), "affine params must still train"
