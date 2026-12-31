"""Step 4: ablation flags and presets. Every flag must change behaviour (and only what it claims),
and every preset must load on every benchmark experiment."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from torch.utils.data import DataLoader, TensorDataset

from core.context_bank import ContextBank
from core.scheduler import VehicleScheduler
from core.server import RSUServer
from core.signature import ContextState, SignatureMaker
from utils.config import ConfigError, available_presets, load_config, parse_cli
from utils.evaluation import BankSnapshot, Evaluator
from utils.logger import generate_run_name
from utils.peft_utils import wrap_with_lora

from tests.test_signature_routing import MAKER, Tiny, sample

REPO = Path(__file__).resolve().parents[1]
BASE = str(REPO / "config" / "config.yaml")
PRESETS = str(REPO / "config" / "presets")
BENCH = sorted((REPO / "config" / "experiments" / "benchmark_24").glob("*.yaml"))

EXPECTED_PRESETS = {
    "full", "no_context", "no_lora", "fedasync", "no_bn_recal", "scratch", "trained_signature",
    "cosine_rule", "no_prototype_norm", "no_compression", "random_scheduler", "lora_product", "sync_fedavg",
    "label_aware",   # an option, not an ablation (step 7b)
    "sync",          # the full method in synchronous rounds (step 8)
}

# preset -> {key: value it must produce}
PRESET_EFFECTS = {
    "no_context": {"context.enabled": False},
    "no_lora": {"adapters.lora.enabled": False},
    "fedasync": {"context.enabled": False, "adapters.enabled": False, "adapters.lora.enabled": False,
                 "base.mixing_alpha": 0.6},
    "no_bn_recal": {"client.bn_recalibration": "off"},
    "scratch": {"model.init": "scratch"},
    "trained_signature": {"context.signature": "trained", "context.rule": "cosine"},
    "cosine_rule": {"context.signature": "pretrained", "context.rule": "cosine", "context.threshold": 0.35},
    "no_compression": {"context.prototype.compression.enabled": False},
    "random_scheduler": {"scheduler.strategy": "random"},
    "lora_product": {"adapters.lora.aggregation": "product"},
    "sync_fedavg": {"mode": "sync", "context.enabled": False, "adapters.enabled": False},
    "label_aware": {"context.label_aware.enabled": True},
    "sync": {"mode": "sync", "context.enabled": True, "adapters.enabled": True},
}


def load(*overrides, exp=None, presets=()):
    return load_config(BASE, exp, list(overrides), list(presets), preset_dir=PRESETS)


def select(cfg, key):
    from omegaconf import OmegaConf
    return OmegaConf.select(cfg, key)


# ── presets ───────────────────────────────────────────────────────────────────

def test_preset_set_is_complete():
    assert set(available_presets(PRESETS)) == EXPECTED_PRESETS


@pytest.mark.parametrize("name", sorted(EXPECTED_PRESETS - {"no_prototype_norm"}))
@pytest.mark.parametrize("exp", BENCH, ids=lambda p: p.stem)
def test_every_preset_loads_on_every_benchmark_config(name, exp):
    cfg = load(exp=str(exp), presets=[name])
    plain = load(exp=str(exp))
    assert cfg.runtime.presets == [name]
    for key, val in PRESET_EFFECTS.get(name, {}).items():
        assert select(cfg, key) == val, key
    # presets never touch the scenario, model architecture, evaluation, budget or logging
    for key in ("scenario", "model.name", "eval", "asynchronous", "synchronous", "seed", "wb", "resources"):
        assert select(cfg, key) == select(plain, key), key


def test_full_preset_is_the_default_method():
    from omegaconf import OmegaConf
    a, b = load(presets=["full"]), load()
    a.runtime.presets = []
    assert OmegaConf.to_container(a) == OmegaConf.to_container(b)


def test_prototype_norm_preset_needs_the_cosine_rule():
    with pytest.raises(ConfigError, match="no effect with context.rule=t2"):
        load(presets=["no_prototype_norm"])
    cfg = load(presets=["trained_signature", "no_prototype_norm"])
    assert cfg.context.prototype.normalize is False and cfg.runtime.presets == ["trained_signature", "no_prototype_norm"]


def test_cli_overrides_win_over_presets():
    cfg = load("base.mixing_alpha=0.3", presets=["fedasync"])
    assert cfg.base.mixing_alpha == 0.3


def test_unknown_preset_and_out_of_scope_keys_are_rejected(tmp_path):
    with pytest.raises(ConfigError, match="Unknown preset 'nope'"):
        load(presets=["nope"])
    (tmp_path / "cheat.yaml").write_text("scenario:\n  num_vehicles: 50\ncontext:\n  k: 2.0\n")
    with pytest.raises(ConfigError, match="outside the method.*scenario.num_vehicles"):
        load_config(BASE, None, [], ["cheat"], preset_dir=str(tmp_path))
    (tmp_path / "old.yaml").write_text("lora:\n  r: 4\n")
    with pytest.raises(ConfigError, match="old config layout"):
        load_config(BASE, None, [], ["old"], preset_dir=str(tmp_path))


def test_parse_cli_preset_forms():
    assert parse_cli(["--preset", "a,b", "seed=1"]) == (None, ["seed=1"], ["a", "b"])
    assert parse_cli(["--preset", "a", "--preset", "b"])[2] == ["a", "b"]
    assert parse_cli(["--preset=a,b"])[2] == ["a", "b"]
    with pytest.raises(ConfigError, match="needs a name"):
        parse_cli(["--preset"])


def test_run_name_shows_presets():
    assert generate_run_name(load()).endswith("-s42")
    assert generate_run_name(load(presets=["no_context", "no_lora"])).endswith("-s42-pre_no_context+no_lora")


@pytest.mark.parametrize("overrides, fragment", [
    (["adapters.enabled=false"], "needs context.enabled=false"),
    (["adapters.enabled=false", "context.enabled=false", "adapters.lora.aggregation=product"], "needs adapters.enabled=true"),
    (["eval.oracle_ensemble=mean"], "eval.oracle_ensemble"),
    (["scheduler.strategy=uniform"], "scheduler.strategy"),
])
def test_invalid_flag_combinations(overrides, fragment):
    with pytest.raises(ConfigError, match=fragment):
        load(*overrides)


# ── context.enabled ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("rule", ["t2", "cosine"])
def test_context_disabled_sends_every_signature_to_context_zero(rule):
    bank = ContextBank(threshold=0.2, ema=0.9, num_phases=3, rule=rule, k=4.0, enabled=False)
    for phase in range(3):
        ctx, stat, new = bank.assign_signature(MAKER(sample(phase, seed=phase)))
        assert ctx == 0 and new == (phase == 0)
        if phase:
            assert bank.is_novel(stat)  # it WOULD have opened a context: the statistic is still reported
    assert len(bank) == 1 and bank.states[0].n == 3 * 400


def test_context_disabled_on_the_legacy_path():
    bank = ContextBank(threshold=0.1, ema=0.9, num_phases=3, enabled=False)
    protos = np.eye(3, dtype=np.float32)  # pairwise cosine distance 1.0
    assert [bank.assign(p)[0] for p in protos] == [0, 0, 0]
    assert len(bank) == 1 and bank.route(protos[2]) == 0
    enabled = ContextBank(threshold=0.1, ema=0.9, num_phases=3)
    assert [enabled.assign(p)[0] for p in protos] == [0, 1, 2]


def _server(*overrides):
    cfg = load_config(None, None, ["scenario.num_phases=3", "scenario.num_vehicles=4", *overrides])
    torch.manual_seed(0)
    model = wrap_with_lora(Tiny(), cfg) if cfg.adapters.lora.enabled else Tiny()
    return RSUServer(cfg, model, 4, [1000, 1000, 1000], verbose=False), model


def _upload(server, vehicle, phase, shift):
    arrays = [a + shift if np.issubdtype(a.dtype, np.floating) else a
              for a in parameters_to_ndarrays(server.adapters.compose(0))]
    res = FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                 num_examples=250, metrics={"loss": 1.0})
    return server.handle_update(vehicle, res, phase, staleness=1.0)


def test_server_without_contexts_keeps_one_adapter():
    server, _ = _server("context.enabled=false")
    for phase in range(3):
        _, ctx = server.dispatch(phase, MAKER(sample(phase, seed=phase)))
        assert ctx == 0 and _upload(server, phase, phase, 0.1) == 0
    snap = server.snapshot()
    assert set(snap.adapters) == {0} and snap.phase_to_context == {0: {0}, 1: {0}, 2: {0}}
    assert snap.assignment_counts == {(0, 0): 1, (0, 1): 1, (0, 2): 1}


# ── adapters.enabled ──────────────────────────────────────────────────────────

def test_no_adapter_split_mixes_the_whole_model_at_base_rate():
    server, model = _server("adapters.enabled=false", "context.enabled=false", "adapters.lora.enabled=false",
                            "base.mixing_alpha=0.5", "aggregation.staleness.enabled=false",
                            "aggregation.sample_weighting=false")
    assert server.adapters.adapter_idx == [] and not server.adapters.has_adapters
    before = parameters_to_ndarrays(server.adapters.base)
    params, ctx = server.dispatch(0, MAKER(sample(0, seed=0)))
    assert all(np.array_equal(a, b) for a, b in zip(parameters_to_ndarrays(params), before))
    _upload(server, 0, 0, 1.0)
    after = parameters_to_ndarrays(server.adapters.base)
    # every array, classifier head included, moved by alpha * shift = 0.5
    assert len(after) == len(model.state_dict())
    for a, b in zip(before, after):
        assert np.allclose(b - a, 0.5, atol=1e-6)
    assert server.snapshot().adapters == {}


# ── context.prototype.normalize ───────────────────────────────────────────────

def test_prototype_normalize_flag_on_the_legacy_path():
    raw = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    on = ContextBank(threshold=0.5, ema=0.5, num_phases=1)
    off = ContextBank(threshold=0.5, ema=0.5, num_phases=1, normalize=False)
    on.assign(raw), off.assign(raw)
    assert np.isclose(np.linalg.norm(on.prototypes[0]), 1.0)
    assert np.allclose(off.prototypes[0], raw)
    # a parallel prototype 10x longer: same distance (0) for both, but the raw EMA is pulled by length
    on.assign(10 * raw), off.assign(10 * raw)
    assert np.isclose(np.linalg.norm(on.prototypes[0]), 1.0)
    assert np.allclose(off.prototypes[0], 5.5 * raw)


def test_prototype_normalize_flag_on_the_signature_path():
    maker = SignatureMaker({"enabled": False}, normalize=False)
    a, b = maker(sample(0, seed=1)), maker(10 * sample(0, seed=2))
    assert not np.isclose(np.linalg.norm(a.proto), 1.0)
    st = ContextState.from_signature(a)
    st.merge(b, ema=0.5, normalize=False)
    assert np.allclose(st.proto, 0.5 * a.proto + 0.5 * b.proto)


# ── scheduler.strategy=random ─────────────────────────────────────────────────

def test_random_scheduler_is_seeded_and_differs_from_round_robin():
    random.seed(0)
    rr = VehicleScheduler("round_robin", 6)
    rnd = VehicleScheduler("random", 6)
    order_rr = [rr.next() for _ in range(6)]
    order_rnd = [rnd.next() for _ in range(6)]
    assert order_rr == list(range(6)) and sorted(order_rnd) == list(range(6)) and order_rnd != order_rr
    random.seed(0)
    again = VehicleScheduler("random", 6)
    assert [again.next() for _ in range(6)] == order_rnd


# ── eval.oracle_ensemble ──────────────────────────────────────────────────────

def _two_context_snapshot(model):
    """Phase 0 trained into contexts 0 (3 uploads) and 1 (1 upload). Heads have zero weights, so the
    logits are the biases: context 0 -> [3, 0, 0] (small, class 0); context 1 -> [0, 50, 49.9]
    (large, class 1). Raw mean -> class 1; mean of L2-normalised -> [0.5, 0.354, 0.353] -> class 0."""
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    keys = list(state)
    head = [i for i, k in enumerate(keys) if k.startswith("fc.")]
    base = [i for i in range(len(keys)) if i not in head]

    def adapter(bias):
        return [np.array(bias, dtype=np.float32) if keys[i].endswith("bias") else np.zeros_like(state[keys[i]])
                for i in head]

    return BankSnapshot(
        base=[state[keys[i]] for i in base], adapters={0: adapter([3, 0, 0]), 1: adapter([0, 50, 49.9])},
        prototypes={}, phase_to_context={0: {0, 1}}, base_idx=base, lora_idx=head, total_len=len(keys),
        assignment_counts={(0, 0): 3, (1, 0): 1},
    )


@pytest.mark.parametrize("mode, expected", [("l2", 1.0), ("raw", 0.0), ("top", 1.0)])
def test_oracle_ensemble_modes(mode, expected):
    model = Tiny()
    x = torch.randn(40, 16)
    loader = DataLoader(TensorDataset(x, torch.zeros(40, dtype=torch.long)), batch_size=20)
    ev = Evaluator(model, [loader], torch.device("cpu"),
                   {"routing": "oracle", "primary": "oracle", "oracle_ensemble": mode, "vehicle_size": 20})
    snap = _two_context_snapshot(model)
    assert ev._oracle_contexts(snap, 0) == ([0] if mode == "top" else [0, 1])
    assert ev.evaluate(snap)["oracle"][1]["accuracy"] == expected
