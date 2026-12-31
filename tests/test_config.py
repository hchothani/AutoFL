"""Config schema, legacy-key rejection, validation and benchmark-config tests (no torch needed)."""

import re
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from utils.config import AutoFLConfig, ConfigError, LEGACY_KEYS, load_config, parse_cli
from utils.logger import generate_run_name

REPO = Path(__file__).resolve().parents[1]
BASE = str(REPO / "config" / "config.yaml")
BENCH_DIR = REPO / "config" / "experiments" / "benchmark_24"


def load(*overrides, exp=None):
    return load_config(BASE, exp, list(overrides))


# ── loading ────────────────────────────────────────────────────────────────────

def test_base_config_loads_with_current_values():
    cfg = load()
    assert cfg.mode == "async" and cfg.seed == 42
    assert cfg.scenario.workload == "cifar10" and cfg.scenario.num_phases == 5 and cfg.scenario.num_vehicles == 5
    assert cfg.client.optimizer.lr == 0.01 and cfg.client.local_epochs == 3 and cfg.client.batch_size == 32
    assert cfg.base.mixing_alpha == 0.1 and cfg.adapters.mixing_alpha == 0.9
    assert cfg.context.prototype.ema == 0.9 and cfg.context.threshold == 0.35
    assert cfg.scheduler.strategy == "round_robin" and cfg.asynchronous.max_workers == 5
    assert cfg.eval.batch_size == 128 and cfg.runtime.num_classes is None


def test_schema_defaults_alone_are_valid():
    cfg = load_config(None, None, [])
    assert OmegaConf.to_object(cfg) == AutoFLConfig()


def test_cli_overrides_apply():
    cfg = load("asynchronous.budget=60", "context.threshold=0.3", "mode=sync", "seed=7")
    assert cfg.asynchronous.budget == 60 and cfg.mode == "sync" and cfg.seed == 7
    assert cfg.context.threshold == pytest.approx(0.3) and isinstance(cfg.context.threshold, float)


def test_parse_cli_finds_experiment_with_or_without_extension():
    for name in ("simple_cnn_cifar10_5c_iid", "simple_cnn_cifar10_5c_iid.yaml"):
        exp, ov, presets = parse_cli(["--config-path", str(BENCH_DIR), "--config-name", name, "seed=3"])
        assert exp.endswith("simple_cnn_cifar10_5c_iid.yaml") and ov == ["seed=3"] and presets == []
    with pytest.raises(ConfigError, match="not found"):
        parse_cli(["--config-path", str(BENCH_DIR), "--config-name", "nope"])


# ── rejection of old keys, typos, bad values ───────────────────────────────────

@pytest.mark.parametrize("override, replacement", [
    ("async.enabled=true", "mode"),
    ("cl.num_experiences=5", "scenario.num_phases"),
    ("server.num_clients=10", "scenario.num_vehicles"),
    ("dataset.workload=cifar100", "scenario.workload"),
    ("lora.r=4", "adapters.lora"),
    ("context.compression.enabled=true", "context.prototype.compression"),
    ("async.waiting_interval=5", "asynchronous.eval_every"),
    ("asynchronous.total_train_time=60", "asynchronous.budget"),
    ("asynchronous.eval_interval=5", "asynchronous.eval_every"),
    ("client.delay.enabled=true", "system model"),
    ("client.simulate_delay=true", "system model"),
    ("client.learning_rate=0.1", "client.optimizer.lr"),
    ("latency.enabled=true", "system.*"),
    ("synchronous.num_rounds=5", "asynchronous.budget"),
    ("server.num_rounds=5", "asynchronous.budget"),
    ("synchronous.fraction_fit=0.5", "synchronous.vehicles_per_round"),
    ("synchronous.min_fit=3", "synchronous.vehicles_per_round"),
])
def test_legacy_cli_keys_are_rejected_with_pointer(override, replacement):
    with pytest.raises(ConfigError) as e:
        load(override)
    assert "old config layout" in str(e.value) and replacement in str(e.value)


def test_legacy_yaml_file_is_rejected(tmp_path):
    exp = tmp_path / "old.yaml"
    exp.write_text("model:\n  name: resnet18\ndataset:\n  workload: cifar100\nserver:\n  num_clients: 10\n")
    with pytest.raises(ConfigError) as e:
        load(exp=str(exp))
    msg = str(e.value)
    assert "dataset.workload  ->  scenario.workload" in msg and "server.num_clients  ->  scenario.num_vehicles" in msg


def test_every_legacy_pattern_is_rejected():
    for key in LEGACY_KEYS:
        concrete = key[:-2] + ".x" if key.endswith(".*") else key
        with pytest.raises(ConfigError, match="old config layout"):
            load(f"{concrete}=1")


@pytest.mark.parametrize("override, fragment", [
    ("scenario.workloadd=cifar10", "Unknown key"),
    ("eval.routng=both", "Unknown key"),
    ("scenario.num_phases=abc", "Invalid value"),
    ("mode=semi", "mode='semi' must be one of"),
    ("scenario.split=dirichlet", "scenario.split"),
    ("scheduler.strategy=normal", "scheduler.strategy"),
    ("context.threshold=high", "context.threshold"),
    ("context.threshold=3.5", "must be in (0, 2]"),
    ("base.mixing_alpha=1.5", "base.mixing_alpha"),
    ("scenario.workload=imagenet", "scenario.workload"),
    ("model.name=vit", "model.name"),
    ("synchronous.vehicles_per_round=99", "synchronous.vehicles_per_round"),
    ("runtime.num_classes=10", "runtime"),
    ("model.init=pretrained", "model.init"),
    ("client.bn_recalibration=always", "client.bn_recalibration"),
    ("client.bn_recalibration_batches=0", "client.bn_recalibration_batches"),
    ("adapters.lora.aggregation=svd", "adapters.lora.aggregation"),
])
def test_invalid_configs_fail_with_readable_message(override, fragment):
    with pytest.raises(ConfigError) as e:
        load(override)
    assert fragment in str(e.value)


def test_eval_primary_must_be_enabled():
    with pytest.raises(ConfigError, match="eval.primary"):
        load("eval.routing=oracle", "eval.primary=routed")
    assert load("eval.routing=oracle", "eval.primary=oracle").eval.primary == "oracle"


def test_struct_mode_blocks_new_keys_after_load():
    cfg = load()
    with pytest.raises(Exception):
        cfg.scenario.new_key = 1
    cfg.runtime.num_classes = 10  # runtime fields are settable by main.py
    cfg.context.threshold = 0.42


# ── benchmark_24 configs ───────────────────────────────────────────────────────

BENCH_FILES = sorted(BENCH_DIR.glob("*.yaml"))


def test_benchmark_suite_is_complete():
    assert len(BENCH_FILES) == 24


@pytest.mark.parametrize("path", BENCH_FILES, ids=lambda p: p.stem)
def test_benchmark_config_matches_its_name_and_base(path):
    m = re.fullmatch(r"(simple_cnn|resnet18)_(cifar10|cifar100|gtsrb)_(5|10)c_(iid|niid)", path.stem)
    assert m, path.stem
    cfg = load(exp=str(path))
    assert (cfg.model.name, cfg.scenario.workload, cfg.scenario.num_vehicles, cfg.scenario.split) == \
        (m.group(1), m.group(2), int(m.group(3)), m.group(4))
    # everything else is inherited from the base config untouched
    base = OmegaConf.to_container(load())
    mine = OmegaConf.to_container(cfg)
    for key in ("model", "scenario"):
        base.pop(key), mine.pop(key)
    assert mine == base


# ── run names ──────────────────────────────────────────────────────────────────

def test_run_name_is_readable_and_pure():
    cfg = load()
    before = OmegaConf.to_container(cfg)
    assert generate_run_name(cfg) == "cifar10-simple_cnn-5v-iid-t2_k4-async-round_robin-comp-lora-5ph-s42"
    assert OmegaConf.to_container(cfg) == before
    legacy = load("context.signature=trained", "context.rule=cosine", "context.threshold=0.3",
                  "context.prototype.compression.enabled=false")
    assert generate_run_name(legacy) == \
        "cifar10-simple_cnn-5v-iid-tau_0.3-sig_trained-async-round_robin-no_comp-lora-5ph-s42"


def test_norm_mode_flag():
    import pytest as _pt
    from utils.config import ConfigError, load_config
    assert load_config(None, None, []).client.norm_mode == "train"
    assert load_config(None, None, ["client.norm_mode=frozen"]).client.norm_mode == "frozen"
    with _pt.raises(ConfigError):
        load_config(None, None, ["client.norm_mode=bogus"])


def test_model_init_resolves_pretrained_per_architecture():
    from utils.config import resolve_pretrained
    assert load().model.init == "auto"
    assert resolve_pretrained(load("model.name=resnet18")) is True
    assert resolve_pretrained(load("model.name=simple_cnn")) is False
    assert resolve_pretrained(load("model.name=resnet18", "model.init=scratch")) is False
    assert resolve_pretrained(load("model.name=mobilenet_v2", "model.init=imagenet")) is True
    with pytest.raises(ConfigError, match="no ImageNet weights"):
        load("model.name=simple_cnn", "model.init=imagenet")


def test_bn_recalibration_and_lora_aggregation_defaults():
    cfg = load()
    assert cfg.client.bn_recalibration == "arrival"
    assert cfg.adapters.lora.aggregation == "factors"
    assert load("adapters.lora.aggregation=product").adapters.lora.aggregation == "product"
    with pytest.raises(ConfigError, match="aggregation.strategy=fedasync"):
        load("adapters.lora.aggregation=product", "aggregation.strategy=unweighted")


def test_context_signature_and_rule_flags():
    cfg = load()
    assert (cfg.context.signature, cfg.context.rule, cfg.context.k) == ("pretrained", "t2", 4.0)
    assert load("context.signature=trained", "context.rule=cosine").context.signature == "trained"
    assert load("context.rule=cosine").context.rule == "cosine"  # fixed-encoder cosine ablation
    with pytest.raises(ConfigError, match="context.rule=t2 needs context.signature=pretrained"):
        load("context.signature=trained")
    for bad, frag in (("context.signature=both", "context.signature"), ("context.rule=l2", "context.rule"),
                      ("context.k=0", "context.k")):
        with pytest.raises(ConfigError, match=frag):
            load(bad)
