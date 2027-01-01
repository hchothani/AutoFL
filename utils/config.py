"""
utils/config.py
========================================================================================
Typed configuration schema, loader and validation for AutoFL.

Load order (later wins):
    schema defaults  ->  config/config.yaml  ->  --config-path/--config-name file
                     ->  --preset name[,name...] (config/presets/<name>.yaml, in order)  ->  CLI key=value

Presets are method ablations: they may only touch the method's own keys (PRESET_KEYS), never the
scenario, model architecture, evaluation, budget or logging, so a preset run is always comparable to
the full method on the same experiment config.

Guarantees:
  * Unknown keys and typos fail at startup (OmegaConf struct mode on a dataclass schema).
  * Keys from the pre-schema layout are rejected with a pointer to their replacement.
  * Types are enforced; choice fields and cross-field constraints are checked in validate().
  * `runtime.*` is filled by main.py (dataset metadata, git info) and must not be set by users.
========================================================================================
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import ConfigKeyError, ValidationError


# ──────────────────────────────────────────────────────────────────────────────
# Schema
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ScenarioCfg:
    workload: str = "cifar10"            # see workloads/__init__.py
    data_dir: str = "./data"
    num_phases: int = 5                  # 1 = static FL (no continual learning)
    num_vehicles: int = 5                # size of the vehicle pool
    split: str = "iid"                   # iid | niid
    alpha: float = 0.5                   # Dirichlet concentration for niid
    # What distinguishes the true contexts (ground truth for scoring only; the RSU never sees it):
    #   class_il:  each context is a disjoint group of classes
    #   domain_il: every context has all classes, under a different condition (scenario.domains),
    #              on a disjoint shard of the images
    type: str = "class_il"
    # True context of each phase, e.g. [0, 1, 2, 0, 1] (recurring). null = [0, 1, ..., num_phases-1].
    # New contexts must appear in order (0 first, then 1, ...).
    schedule: Optional[List[int]] = None
    class_order: str = "natural"         # class_il: natural | shuffled (seeded permutation of the classes)
    domains: List[str] = field(default_factory=lambda: ["clear", "night", "fog", "rain", "blur"])
    severity: int = 3                    # domain_il: corruption severity 1-5 (CIFAR-10-C style)


@dataclass
class ModelCfg:
    name: str = "simple_cnn"             # see models/__init__.py
    # auto: ImageNet weights when the architecture has them (models.PRETRAINED_MODELS), else scratch
    # imagenet: require ImageNet weights | scratch: random initialisation (ablation)
    init: str = "auto"


@dataclass
class OptimizerCfg:
    name: str = "sgd"                    # sgd
    lr: float = 0.01
    momentum: float = 0.0
    weight_decay: float = 0.0


@dataclass
class ClientCfg:
    local_epochs: int = 3
    batch_size: int = 32
    # train: BatchNorm/InstanceNorm update normally during local training (behaviour of the ResNet
    # runs that learned, 6fa2933). frozen: they stay in eval mode (c8bab4d); with ResNet-18 the
    # vehicles then fail to learn even locally (loss stays at ln 2 on 2-class phases).
    norm_mode: str = "train"
    # arrival: a vehicle re-estimates BatchNorm running statistics on its own (unlabeled) data when
    # it receives a model, before using it; test vehicles do the same on their test chunk. Averaged
    # BN statistics do not match averaged weights (learnability E2/E3: served 0.50 -> 0.92 recal).
    # off: use the running statistics as aggregated.
    bn_recalibration: str = "arrival"
    bn_recalibration_batches: int = 50   # max batches of local data used for re-estimation
    optimizer: OptimizerCfg = field(default_factory=OptimizerCfg)


@dataclass
class ResourcesCfg:
    num_cpus: float = 2.0                # per vehicle / Ray worker
    num_gpus: float = 0.2                # per vehicle / Ray worker (0 = CPU)
    max_concurrency: Optional[int] = None  # caps Ray's total CPUs/GPUs to N vehicles' worth


@dataclass
class AsynchronousCfg:
    # simulated: virtual clock; job durations come from the system model (measured per-sample
    #            compute cost x vehicle speed + payload bytes / bandwidth), arrivals are applied in
    #            simulated-time order, so a run is a function of its seed (not of GPU load).
    # wall:      real time; arrivals in the order Ray jobs finish. Network time and vehicle
    #            slowdown are slept, so both clocks use the same system model.
    clock: str = "simulated"
    budget: float = 900.0                # seconds of training on the clock, split evenly across phases (both modes)
    eval_every: float = 10.0             # seconds (same clock) between evaluations (both modes)
    staleness: str = "versions"          # versions: updates since dispatch | seconds: time since dispatch
    max_workers: Optional[int] = 5       # vehicles in flight = Ray workers (null = from CPU count)


@dataclass
class SystemCfg:
    """Vehicle hardware and network model (both clocks; also the sync runner's simulated time)."""
    speed_spread: float = 0.5            # per-vehicle slowdown ~ LogNormal(0, spread), median 1 (0 = identical)
    compute_scale: float = 1.0           # median vehicle compute time / measured time on the profiling GPU
    bandwidth_down_mbps: float = 100.0   # RSU -> vehicle
    bandwidth_up_mbps: float = 50.0      # vehicle -> RSU
    latency_s: float = 0.01              # per transfer (fixed round-trip set-up time; assumption)
    profile: str = "cache"               # cache: reuse a stored per-sample cost profile | fresh: re-measure
    profile_batches: int = 10            # timed batches per cost measurement


@dataclass
class SynchronousCfg:
    # Rounds run on the simulated clock for asynchronous.budget seconds (each round as long as its
    # slowest vehicle's job), so sync and async are compared at equal simulated time.
    # Vehicles trained per round. null = asynchronous.max_workers: the RSU serves as many vehicles
    # at once as in async mode, so the two modes differ only in schedule and aggregation.
    vehicles_per_round: Optional[int] = None


@dataclass
class StalenessCfg:
    enabled: bool = True
    a: float = 0.5                       # fedasync polynomial decay: (t + 1)^-a
    paflm_alpha: float = 0.5             # asyncfeded (PAFLM) staleness base


@dataclass
class AggregationCfg:
    strategy: str = "fedasync"           # fedasync | asyncfeded | unweighted
    staleness: StalenessCfg = field(default_factory=StalenessCfg)
    sample_weighting: bool = True        # scale an upload's mixing weight by its amount of data
    # what the data amount is divided by (async; sync rounds are a sample-weighted mean either way):
    #   relative:    mean data per vehicle in the phase -> an average vehicle gets weight 1, so the
    #                mixing rate is the per-upload step of FedAsync whatever the pool size
    #   phase_total: all of the phase's data in the pool (before the async/sync diagnostic) -> the step shrinks as 1/pool size
    sample_weight_norm: str = "relative"


@dataclass
class BaseCfg:
    mixing_alpha: float = 0.1            # FedAsync mixing rate of the shared backbone


@dataclass
class LoraCfg:
    enabled: bool = True                 # wraps every Linear and (non-depthwise) Conv2d
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    # factors: mix lora_A and lora_B element-wise like every other weight
    # product: mix the low-rank update B@A and re-factor it to rank r (exact best rank-r)
    aggregation: str = "factors"


@dataclass
class AdaptersCfg:
    # true: the model is split into a shared base + one adapter (LoRA + head + norm layers) per context.
    # false (ablation / plain FedAsync): no split; the whole model is one shared model mixed at
    #   base.mixing_alpha. Needs context.enabled=false (contexts would have nothing to select).
    enabled: bool = True
    mixing_alpha: float = 0.9            # FedAsync mixing rate of a context adapter
    lora: LoraCfg = field(default_factory=LoraCfg)


@dataclass
class CompressionCfg:
    enabled: bool = False
    target_dim: int = 84                 # projection only applies when feature dim > target_dim
    centering: bool = True               # per-vector standardisation before projection
    seed: int = 42                       # fixed so every vehicle uses the same projection


@dataclass
class PrototypeCfg:
    ema: float = 0.9                     # bank prototype <- ema * old + (1 - ema) * incoming
    # true: prototypes are L2-normalised on receipt and the EMA prototype is renormalised after each
    # merge. false (ablation): raw vectors. Cosine distance itself is scale-free, so this only changes
    # how the EMA weights prototypes of different norms; rule=cosine only (t2 does not use prototypes).
    normalize: bool = True
    compression: CompressionCfg = field(default_factory=CompressionCfg)


@dataclass
class LabelAwareCfg:
    # Optional label-aware context identification (step 7b; off by default). Vehicles also send
    # per-class feature statistics (which classes they hold and how many: a disclosure beyond plain
    # FL, like class prototypes in FedProto). The RSU compares with the class mix corrected, so a
    # different class mix of the same context does not open a new one (non-iid over-splitting),
    # merges contexts that share classes and match, and routes unlabeled test vehicles by mixtures
    # of each context's class means. Needs context.signature=pretrained and rule=t2.
    enabled: bool = False
    min_class_count: int = 5             # classes with fewer images are not reported
    merge_every: int = 5                 # consolidation check every N arrivals (0 = never merge)


@dataclass
class ContextCfg:
    # pretrained: every vehicle describes its data with a fixed, frozen ImageNet ResNet-18 context
    #   encoder on un-augmented data, and is routed to a context when it ARRIVES (stateless
    #   vehicles: dispatch = shared base + that context's adapter; test vehicles route the same way).
    # trained (legacy ablation): signature from the vehicle's own model after local training,
    #   assigned on upload; dispatch uses the RSU's memory of each vehicle's last context.
    # false (ablation): no context identification; every vehicle (and test vehicle) uses context 0,
    #   i.e. one shared adapter on top of the shared base.
    enabled: bool = True
    signature: str = "pretrained"
    # t2: two-sample t^2 between the vehicle's per-dimension feature mean/variance and the context's
    #   pooled statistics (~1 for the same distribution); new context when > k. One constant for
    #   every dataset/model (scripts/context_detection_bakeoff.py).
    # cosine: cosine distance between mean signatures; new context when >= threshold.
    rule: str = "t2"
    k: float = 4.0
    threshold: Any = 0.35                # rule=cosine only: cosine distance in (0, 2] (fixed; never fit on test data)
    prototype: PrototypeCfg = field(default_factory=PrototypeCfg)
    label_aware: LabelAwareCfg = field(default_factory=LabelAwareCfg)


@dataclass
class EvalCfg:
    routing: str = "both"                # oracle | routed | both
    primary: str = "routed"              # oracle | routed (must be enabled by routing): the headline eval/accuracy
    vehicle_size: int = 200              # unlabeled samples per test vehicle
    # Oracle mode, phase trained into several contexts: how their outputs are combined.
    # l2: mean of L2-normalised logits | raw: mean of raw logits | top: only the context that received
    # most of the phase's training uploads (no ensemble). Prototype mode never ensembles.
    oracle_ensemble: str = "l2"
    batch_size: int = 128


@dataclass
class SchedulerCfg:
    strategy: str = "round_robin"        # round_robin | random | data_weighted | loss_weighted
    temperature: float = 0.5             # softmax temperature for loss_weighted


@dataclass
class LoggingCfg:
    output_root: str = "outputs"


@dataclass
class WandbCfg:
    entity: Optional[str] = None
    project: str = "autofl"
    mode: str = "online"                 # online | offline | disabled
    group: Optional[str] = None
    run_name_keys: List[str] = field(default_factory=list)


@dataclass
class RuntimeCfg:
    """Filled in by main.py. Never set these in a config file."""
    num_classes: Optional[int] = None
    in_channels: Optional[int] = None
    input_size: Optional[int] = None
    pretrained: Optional[bool] = None    # resolved from model.init
    presets: List[str] = field(default_factory=list)  # --preset names applied (set by the loader)
    git_commit: Optional[str] = None
    git_dirty: Optional[bool] = None


@dataclass
class AutoFLConfig:
    seed: int = 42
    deterministic: bool = False          # cuDNN deterministic kernels (slower)
    mode: str = "async"                  # async | sync
    scenario: ScenarioCfg = field(default_factory=ScenarioCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    client: ClientCfg = field(default_factory=ClientCfg)
    resources: ResourcesCfg = field(default_factory=ResourcesCfg)
    asynchronous: AsynchronousCfg = field(default_factory=AsynchronousCfg)
    synchronous: SynchronousCfg = field(default_factory=SynchronousCfg)
    system: SystemCfg = field(default_factory=SystemCfg)
    aggregation: AggregationCfg = field(default_factory=AggregationCfg)
    base: BaseCfg = field(default_factory=BaseCfg)
    adapters: AdaptersCfg = field(default_factory=AdaptersCfg)
    context: ContextCfg = field(default_factory=ContextCfg)
    scheduler: SchedulerCfg = field(default_factory=SchedulerCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    logging: LoggingCfg = field(default_factory=LoggingCfg)
    wb: WandbCfg = field(default_factory=WandbCfg)
    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)


# ──────────────────────────────────────────────────────────────────────────────
# Keys from the pre-schema layout -> what replaced them
# A trailing ".*" matches the whole subtree.
# ──────────────────────────────────────────────────────────────────────────────

_REMOVED = "removed: it had no effect on the run"

LEGACY_KEYS: Dict[str, str] = {
    "client.num_cpus": "resources.num_cpus",
    "client.num_gpus": "resources.num_gpus",
    "client.max_concurrency": "resources.max_concurrency",
    "client.learning_rate": "client.optimizer.lr",
    "client.simulate_delay": "removed: replaced by the vehicle system model (system.*, asynchronous.clock)",
    "client.min_delay": "removed: replaced by the vehicle system model (system.*, asynchronous.clock)",
    "client.max_delay": "removed: replaced by the vehicle system model (system.*, asynchronous.clock)",
    "client.delay.*": "removed: replaced by the vehicle system model (system.*, asynchronous.clock)",
    "asynchronous.total_train_time": "asynchronous.budget",
    "asynchronous.eval_interval": "asynchronous.eval_every",
    "client.falloff": _REMOVED,
    "server.num_clients": "scenario.num_vehicles",
    "server.num_rounds": "removed: a sync run lasts asynchronous.budget simulated seconds, each round as long as its slowest vehicle",
    "synchronous.num_rounds": "removed: a sync run lasts asynchronous.budget simulated seconds, each round as long as its slowest vehicle",
    "server.fraction_fit": "synchronous.vehicles_per_round (null = asynchronous.max_workers: the same RSU capacity as async)",
    "server.min_fit": "synchronous.vehicles_per_round (null = asynchronous.max_workers: the same RSU capacity as async)",
    "synchronous.fraction_fit": "synchronous.vehicles_per_round (null = asynchronous.max_workers: the same RSU capacity as async)",
    "synchronous.min_fit": "synchronous.vehicles_per_round (null = asynchronous.max_workers: the same RSU capacity as async)",
    "server.fraction_eval": _REMOVED,
    "server.min_eval": _REMOVED,
    "server.strategy": _REMOVED,
    "server.*": "see synchronous.* / scenario.num_vehicles",
    "cl.enabled": "scenario.num_phases (1 = no continual learning)",
    "cl.num_experiences": "scenario.num_phases",
    "cl.strategy": _REMOVED,
    "cl.*": "scenario.num_phases",
    "dataset.workload": "scenario.workload",
    "dataset.split": "scenario.split",
    "dataset.alpha": "scenario.alpha",
    "dataset.data_dir": "scenario.data_dir",
    "dataset.num_classes": "runtime.num_classes (filled automatically from the workload)",
    "dataset.in_channels": "runtime.in_channels (filled automatically from the workload)",
    "dataset.input_size": "runtime.input_size (filled automatically from the workload)",
    "dataset.*": "scenario.*",
    "context.target_proto_dim": _REMOVED,
    "context.compression.*": "context.prototype.compression.*",
    "context.auto_threshold": "context.threshold (a number; 'auto' was removed: it was fit on test data)",
    "lora.target_modules": "removed: it was ignored (every Linear/Conv2d is wrapped)",
    "lora.*": "adapters.lora.*",
    "async.enabled": "mode: async | sync",
    "async.total_train_time": "asynchronous.budget",
    "async.waiting_interval": "asynchronous.eval_every",
    "async.max_workers": "asynchronous.max_workers",
    "async.aggregation_strategy": "aggregation.strategy",
    "async.staleness_alpha": "aggregation.staleness.paflm_alpha",
    "async.fedasync_a": "aggregation.staleness.a",
    "async.use_staleness": "aggregation.staleness.enabled",
    "async.use_sample_weighing": "aggregation.sample_weighting",
    "async.fedasync_mixing_alpha": "base.mixing_alpha / adapters.mixing_alpha (it was overridden by both)",
    "async.client_selection_strategy": "scheduler.strategy",
    "async.loss_temperature": "scheduler.temperature",
    "async.simulate_delay": "removed: replaced by the vehicle system model (system.*, asynchronous.clock)",
    "async.min_delay": "removed: replaced by the vehicle system model (system.*, asynchronous.clock)",
    "async.max_delay": "removed: replaced by the vehicle system model (system.*, asynchronous.clock)",
    "async.send_gradients": "removed: it was never passed to the strategy",
    "async.server_artificial_delay": "removed: it was never passed to the strategy",
    "async.is_streaming": _REMOVED,
    "async.client_local_delay": _REMOVED,
    "async.*": "asynchronous.* / aggregation.* / scheduler.*",
    "eval.seed": "seed (test-vehicle assignment follows the global seed)",
    "latency.*": "removed: network time comes from system.* (bandwidth, latency)",
    "logging.save_client_metrics": _REMOVED,
    "logging.save_server_metrics": _REMOVED,
    "logging.append_run_name_to_dir": _REMOVED,
    "logging.run_output_dir": _REMOVED,
    "suite.*": "removed: suite metadata lives in run_benchmark_24.py",
}

CHOICES: Dict[str, tuple] = {
    "mode": ("async", "sync"),
    "scenario.type": ("class_il", "domain_il"),
    "scenario.class_order": ("natural", "shuffled"),
    "asynchronous.clock": ("simulated", "wall"),
    "asynchronous.staleness": ("versions", "seconds"),
    "system.profile": ("cache", "fresh"),
    "scenario.split": ("iid", "niid"),
    "client.optimizer.name": ("sgd",),
    "aggregation.strategy": ("fedasync", "asyncfeded", "unweighted"),
    "aggregation.sample_weight_norm": ("relative", "phase_total"),
    "scheduler.strategy": ("round_robin", "random", "data_weighted", "loss_weighted"),
    "client.norm_mode": ("frozen", "train"),
    "client.bn_recalibration": ("arrival", "off"),
    "model.init": ("auto", "imagenet", "scratch"),
    "adapters.lora.aggregation": ("factors", "product"),
    "context.signature": ("pretrained", "trained"),
    "context.rule": ("t2", "cosine"),
    "eval.routing": ("oracle", "routed", "both"),
    "eval.primary": ("oracle", "routed"),
    "eval.oracle_ensemble": ("l2", "raw", "top"),
    "wb.mode": ("online", "offline", "disabled"),
}


# Keys a preset may set (prefix match). Everything else is fixed by the experiment config.
PRESET_KEYS = (
    "mode",
    "model.init",
    "client.bn_recalibration",
    "client.norm_mode",
    "aggregation.",
    "base.",
    "adapters.",
    "context.",
    "scheduler.",
)

PRESET_DIR = "config/presets"


class ConfigError(ValueError):
    """Raised for any invalid configuration, with a human-readable message."""


# ──────────────────────────────────────────────────────────────────────────────
# Loading
# ──────────────────────────────────────────────────────────────────────────────

def _flat_keys(node: Any, prefix: str = "") -> List[str]:
    if isinstance(node, dict):
        keys = []
        for k, v in node.items():
            keys.extend(_flat_keys(v, f"{prefix}{k}."))
        return keys or [prefix[:-1]]
    return [prefix[:-1]]


def _legacy_hits(keys: List[str]) -> List[str]:
    hits = []
    for key in keys:
        replacement = LEGACY_KEYS.get(key)
        if replacement is None:
            for pattern, repl in LEGACY_KEYS.items():
                if pattern.endswith(".*") and (key == pattern[:-2] or key.startswith(pattern[:-1])):
                    replacement = repl
                    break
        if replacement is not None:
            hits.append(f"  {key}  ->  {replacement}")
    return hits


def _check_source(container: Dict[str, Any], source: str) -> None:
    keys = [k for k in _flat_keys(container) if k]
    hits = _legacy_hits(keys)
    if hits:
        raise ConfigError(f"[Config] {source} uses keys from the old config layout:\n" + "\n".join(hits))
    if any(k == "runtime" or k.startswith("runtime.") for k in keys):
        raise ConfigError(f"[Config] {source} sets runtime.*, which is filled automatically and must not be set.")


def _load_yaml(path: str) -> Dict[str, Any]:
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=False) or {}
    data.pop("defaults", None)
    return data


def parse_cli(argv: List[str]) -> tuple:
    """Returns (experiment_yaml_path or None, key=value overrides, preset names).

    Presets: --preset a,b  or  --preset a --preset b  (applied in the order given)."""
    exp_path = None
    presets: List[str] = []
    for i, arg in enumerate(argv):
        if arg == "--preset":
            if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
                raise ConfigError("[Config] --preset needs a name (see config/presets/)")
            presets += [n for n in argv[i + 1].split(",") if n]
        elif arg.startswith("--preset="):
            presets += [n for n in arg.split("=", 1)[1].split(",") if n]
    if "--config-path" in argv and "--config-name" in argv:
        cfg_dir = argv[argv.index("--config-path") + 1]
        name = argv[argv.index("--config-name") + 1]
        name = name[:-5] if name.endswith(".yaml") else name
        exp_path = os.path.join(cfg_dir, f"{name}.yaml")
        if not os.path.isfile(exp_path):
            raise ConfigError(f"[Config] Experiment config not found: {exp_path}")
    overrides = [a for a in argv if "=" in a and not a.startswith("--")]
    return exp_path, overrides, presets


def available_presets(preset_dir: str = PRESET_DIR) -> List[str]:
    if not os.path.isdir(preset_dir):
        return []
    return sorted(f[:-5] for f in os.listdir(preset_dir) if f.endswith(".yaml"))


def _load_preset(name: str, preset_dir: str) -> Dict[str, Any]:
    path = os.path.join(preset_dir, f"{name}.yaml")
    if not os.path.isfile(path):
        raise ConfigError(f"[Config] Unknown preset '{name}'. Available: {available_presets(preset_dir)}")
    data = _load_yaml(path)
    label = f"preset '{name}'"
    _check_source(data, label)
    outside = [k for k in _flat_keys(data) if k and not any(
        k == p or (p.endswith(".") and k.startswith(p)) or k.startswith(p + ".") for p in PRESET_KEYS)]
    if outside:
        raise ConfigError(f"[Config] {label} sets keys outside the method ({', '.join(outside)}); presets may "
                          f"only set {list(PRESET_KEYS)} so that runs stay comparable")
    return data


def load_config(
    base_path: Optional[str] = "config/config.yaml",
    exp_path: Optional[str] = None,
    overrides: Optional[List[str]] = None,
    presets: Optional[List[str]] = None,
    preset_dir: str = PRESET_DIR,
) -> DictConfig:
    """Builds the validated config. Raises ConfigError with a readable message on any problem."""
    layers = []
    for path, label in ((base_path, "base config"), (exp_path, "experiment config")):
        if path:
            data = _load_yaml(path)
            _check_source(data, f"{label} '{path}'")
            layers.append((data, f"{label} '{path}'"))
    for name in presets or []:
        layers.append((_load_preset(name, preset_dir), f"preset '{name}'"))
    if overrides:
        cli = OmegaConf.to_container(OmegaConf.from_dotlist(list(overrides)))
        _check_source(cli, "command-line overrides")
        layers.append((cli, "command-line overrides"))

    cfg = OmegaConf.structured(AutoFLConfig)
    for data, label in layers:
        try:
            cfg = OmegaConf.merge(cfg, data)
        except ConfigKeyError as e:
            raise ConfigError(f"[Config] Unknown key in {label}: {e.full_key}  (typo? see utils/config.py)") from None
        except ValidationError as e:
            raise ConfigError(f"[Config] Invalid value in {label} for '{e.full_key}': {e.msg}") from None

    cfg.runtime.presets = list(presets or [])
    validate(cfg)
    return cfg


def load_config_from_argv(argv: Optional[List[str]] = None) -> DictConfig:
    exp_path, overrides, presets = parse_cli(list(sys.argv[1:] if argv is None else argv))
    return load_config("config/config.yaml", exp_path, overrides, presets)


# ──────────────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────────────

def validate(cfg: DictConfig) -> None:
    errors: List[str] = []

    renamed_values = {("eval.routing", "prototype"): "routed", ("eval.primary", "prototype"): "routed"}
    for key, allowed in CHOICES.items():
        val = OmegaConf.select(cfg, key)
        if (key, val) in renamed_values:
            errors.append(f"{key}={val!r} was renamed to {renamed_values[(key, val)]!r}")
        elif val not in allowed:
            errors.append(f"{key}={val!r} must be one of {list(allowed)}")

    if cfg.eval.routing != "both" and cfg.eval.primary != cfg.eval.routing:
        errors.append(f"eval.primary={cfg.eval.primary!r} is not enabled by eval.routing={cfg.eval.routing!r}")

    tau = cfg.context.threshold
    if isinstance(tau, str):
        if tau.strip().lower() == "auto":
            errors.append("context.threshold=auto was removed: its regression formula was fit on test data. "
                          "Use a number (0.35 is what auto resolved to in every run so far)")
            tau = None
        else:
            try:
                tau = float(tau)
            except ValueError:
                errors.append(f"context.threshold={tau!r} must be a number in (0, 2]")
                tau = None
    if isinstance(tau, (int, float)) and not isinstance(tau, bool):
        if not 0.0 < float(tau) <= 2.0:
            errors.append(f"context.threshold={tau} must be in (0, 2]")
        else:
            cfg.context.threshold = float(tau)
    elif tau is not None:
        errors.append(f"context.threshold={tau!r} must be a number in (0, 2]")

    positives = {
        "scenario.num_phases": cfg.scenario.num_phases,
        "scenario.num_vehicles": cfg.scenario.num_vehicles,
        "client.local_epochs": cfg.client.local_epochs,
        "client.batch_size": cfg.client.batch_size,
        "client.optimizer.lr": cfg.client.optimizer.lr,
        "asynchronous.budget": cfg.asynchronous.budget,
        "asynchronous.eval_every": cfg.asynchronous.eval_every,
        "system.compute_scale": cfg.system.compute_scale,
        "system.bandwidth_down_mbps": cfg.system.bandwidth_down_mbps,
        "system.bandwidth_up_mbps": cfg.system.bandwidth_up_mbps,
        "system.profile_batches": cfg.system.profile_batches,
        "eval.vehicle_size": cfg.eval.vehicle_size,
        "eval.batch_size": cfg.eval.batch_size,
        "scenario.alpha": cfg.scenario.alpha,
        "scheduler.temperature": cfg.scheduler.temperature,
        "adapters.lora.r": cfg.adapters.lora.r,
        "client.bn_recalibration_batches": cfg.client.bn_recalibration_batches,
        "context.k": cfg.context.k,
    }
    errors += [f"{k}={v} must be > 0" for k, v in positives.items() if not v > 0]

    unit_interval = {
        "base.mixing_alpha": cfg.base.mixing_alpha,
        "adapters.mixing_alpha": cfg.adapters.mixing_alpha,
        "context.prototype.ema": cfg.context.prototype.ema,
        "adapters.lora.dropout": cfg.adapters.lora.dropout,
    }
    errors += [f"{k}={v} must be in [0, 1]" for k, v in unit_interval.items() if not 0.0 <= v <= 1.0]

    from workloads.corruptions import CORRUPTIONS
    sched = cfg.scenario.schedule
    if sched is not None:
        sched = list(sched)
        if len(sched) != cfg.scenario.num_phases:
            errors.append(f"scenario.schedule has {len(sched)} entries but scenario.num_phases={cfg.scenario.num_phases}")
        seen_max = -1
        for c in sched:
            if not isinstance(c, int) or c < 0 or c > seen_max + 1:
                errors.append(f"scenario.schedule={sched}: contexts must be integers that first appear in order "
                              f"(0, then 1, ...)")
                break
            seen_max = max(seen_max, c)
    n_true = (max(sched) + 1) if sched else cfg.scenario.num_phases
    if cfg.scenario.type == "domain_il":
        bad = [d for d in cfg.scenario.domains if d not in CORRUPTIONS]
        if bad:
            errors.append(f"scenario.domains: unknown {bad}; available {sorted(CORRUPTIONS)}")
        if len(cfg.scenario.domains) < n_true:
            errors.append(f"scenario.type=domain_il needs one domain per true context: {n_true} contexts, "
                          f"{len(cfg.scenario.domains)} scenario.domains")
    if not 1 <= cfg.scenario.severity <= 5:
        errors.append("scenario.severity must be in 1..5")
    if cfg.system.speed_spread < 0 or cfg.system.latency_s < 0:
        errors.append("system.speed_spread and system.latency_s must be >= 0")
    vpr = cfg.synchronous.vehicles_per_round
    if vpr is not None and not 0 < vpr <= cfg.scenario.num_vehicles:
        errors.append("synchronous.vehicles_per_round must be in [1, scenario.num_vehicles] (or null)")
    if cfg.asynchronous.max_workers is not None and cfg.asynchronous.max_workers < 1:
        errors.append("asynchronous.max_workers must be >= 1 (or null)")
    if cfg.mode == "sync" and cfg.asynchronous.clock != "simulated":
        errors.append("mode=sync runs on the simulated clock only (asynchronous.clock=simulated)")
    if cfg.resources.num_gpus < 0 or cfg.resources.num_cpus <= 0:
        errors.append("resources.num_cpus must be > 0 and resources.num_gpus >= 0")

    from workloads import _WORKLOAD_REGISTRY  # lightweight: registry only
    if cfg.scenario.workload not in _WORKLOAD_REGISTRY:
        errors.append(f"scenario.workload={cfg.scenario.workload!r} must be one of {sorted(_WORKLOAD_REGISTRY)}")

    from models import SUPPORTED_MODELS
    from models import PRETRAINED_MODELS
    if cfg.model.name.lower() not in SUPPORTED_MODELS:
        errors.append(f"model.name={cfg.model.name!r} must be one of {list(SUPPORTED_MODELS)}")
    elif cfg.model.init == "imagenet" and cfg.model.name.lower() not in PRETRAINED_MODELS:
        errors.append(f"model.init=imagenet: '{cfg.model.name}' has no ImageNet weights "
                      f"(available for {list(PRETRAINED_MODELS)})")

    la = cfg.context.label_aware
    if la.enabled and (cfg.context.signature != "pretrained" or cfg.context.rule != "t2" or not cfg.context.enabled):
        errors.append("context.label_aware.enabled needs context.enabled=true, context.signature=pretrained "
                      "and context.rule=t2")
    if la.min_class_count < 2 or la.merge_every < 0:
        errors.append("context.label_aware: min_class_count must be >= 2 and merge_every >= 0")
    if cfg.context.rule == "t2" and cfg.context.signature != "pretrained":
        errors.append("context.rule=t2 needs context.signature=pretrained (per-dimension statistics "
                      "come from the fixed context encoder)")

    if not cfg.adapters.enabled and cfg.context.enabled:
        errors.append("adapters.enabled=false needs context.enabled=false (without per-context adapters "
                      "there is nothing for a context to select)")
    if not cfg.adapters.enabled and cfg.adapters.lora.aggregation == "product":
        errors.append("adapters.lora.aggregation=product needs adapters.enabled=true (LoRA pairs are mixed "
                      "as part of the adapter)")
    if not cfg.context.prototype.normalize and cfg.context.rule == "t2":
        errors.append("context.prototype.normalize=false has no effect with context.rule=t2 (t2 uses the "
                      "pooled feature statistics, not prototypes); use it with context.rule=cosine")

    if cfg.adapters.lora.aggregation == "product" and cfg.aggregation.strategy != "fedasync":
        errors.append("adapters.lora.aggregation=product needs aggregation.strategy=fedasync "
                      "(it mixes B@A with the FedAsync weight)")

    if errors:
        raise ConfigError("[Config] Invalid configuration:\n" + "\n".join(f"  - {e}" for e in errors))


def to_plain_dict(node: Any) -> Dict[str, Any]:
    """Resolved plain-dict view of a (sub)config, for code that takes dicts."""
    if OmegaConf.is_config(node):
        return OmegaConf.to_container(node, resolve=True)
    return dict(node or {})


def resolve_pretrained(cfg: DictConfig) -> bool:
    """Whether the model is built from ImageNet weights (model.init after resolving 'auto')."""
    from models import PRETRAINED_MODELS
    if cfg.model.init == "scratch":
        return False
    if cfg.model.init == "imagenet":
        return True
    return cfg.model.name.lower() in PRETRAINED_MODELS


def scenario_schedule(cfg: DictConfig) -> List[int]:
    """True context of every phase (scenario.schedule, default one new context per phase)."""
    sched = cfg.scenario.schedule
    return [int(c) for c in sched] if sched is not None else list(range(cfg.scenario.num_phases))


def num_true_contexts(cfg: DictConfig) -> int:
    return max(scenario_schedule(cfg)) + 1
