"""Vehicle system model: how long a vehicle's job takes and how many bytes it moves.

Used by both clocks (asynchronous.clock) and by the sync runner's simulated time.

Job of a vehicle that arrives at the RSU (pretrained-signature path):
    1. compute its data signature with the fixed context encoder   (compute)
    2. send the signature                                           (uplink)
    3. receive the model (shared base + its context's adapter)      (downlink)
    4. re-estimate BatchNorm statistics on its data                 (compute)
    5. train local_epochs over its data                             (compute)
    6. send the trained model                                       (uplink)

compute seconds = slowdown(vehicle) * compute_scale * measured per-sample cost * samples
network seconds = latency + bytes * 8 / bandwidth, per transfer

The per-sample costs are measured on this machine's GPU with the actual model, batch size and
data (profile_costs), alone on the device, then cached so every run of the same setup uses the
same numbers: durations, and so arrival order and staleness, then depend only on the seed.
The only assumptions are the vehicle slowdown spread, compute_scale and the link parameters.
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from utils.seeding import derive_seed

PROFILE_CACHE = Path(".cache/cost_profiles.json")


@dataclass
class CostProfile:
    """Measured seconds per sample on the profiling device."""
    train_s: float       # one SGD step's share per sample (forward + backward + update), incl. data loading
    forward_s: float     # forward pass in BN-statistics mode (BatchNorm re-estimation), per sample
    signature_s: float   # context-encoder forward pass, per sample (0 when no signature is used)
    device: str
    key: str


@dataclass
class Job:
    vehicle: int
    phase: int
    samples: int
    signature_s: float
    down_s: float
    compute_s: float     # BN re-estimation + training
    up_s: float
    bytes_down: int
    bytes_up: int

    @property
    def total_s(self) -> float:
        return self.signature_s + self.down_s + self.compute_s + self.up_s


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _round(x: float) -> float:
    """3 significant digits: the profile is a measurement, not more precise than that."""
    return float(f"{x:.3g}") if x > 0 else 0.0


def profile_key(cfg, device: torch.device) -> str:
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    parts = [cfg.model.name, cfg.scenario.workload, str(cfg.runtime.input_size), f"bs{cfg.client.batch_size}",
             f"lora{int(cfg.adapters.lora.enabled)}r{cfg.adapters.lora.r}", cfg.client.norm_mode,
             f"init_{cfg.runtime.pretrained}", f"sig_{cfg.context.signature}", name]
    return "|".join(str(p) for p in parts)


def profile_costs(cfg, model_fn: Callable, loader, device: torch.device,
                  encoder: Optional[torch.nn.Module] = None) -> CostProfile:
    """Times the real per-sample work of a vehicle on `device`, after a warm-up batch."""
    from core.training import local_train, recalibrate_bn
    from utils.config import to_plain_dict

    batches = cfg.system.profile_batches
    bs = cfg.client.batch_size
    n = min(len(loader.dataset), batches * bs)
    subset = torch.utils.data.Subset(loader.dataset, list(range(n)))
    sub_loader = torch.utils.data.DataLoader(subset, batch_size=bs, shuffle=True)
    warm_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(loader.dataset, list(range(min(n, bs)))), batch_size=bs)

    model = model_fn().to(device)
    opt_cfg = to_plain_dict(cfg.client.optimizer)

    local_train(model, warm_loader, 1, opt_cfg, device, cfg.client.norm_mode)
    _sync(device)
    t0 = time.perf_counter()
    local_train(model, sub_loader, 1, opt_cfg, device, cfg.client.norm_mode)
    _sync(device)
    train_s = (time.perf_counter() - t0) / n

    recalibrate_bn(model, warm_loader, device)
    _sync(device)
    t0 = time.perf_counter()
    used = recalibrate_bn(model, sub_loader, device)
    _sync(device)
    forward_s = (time.perf_counter() - t0) / n if used else 0.0

    signature_s = 0.0
    if encoder is not None:
        encoder.features(warm_loader, device)
        _sync(device)
        t0 = time.perf_counter()
        encoder.features(sub_loader, device)
        _sync(device)
        signature_s = (time.perf_counter() - t0) / n

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return CostProfile(_round(train_s), _round(forward_s), _round(signature_s),
                       torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                       profile_key(cfg, device))


def load_or_profile(cfg, model_fn: Callable, loader, device: torch.device,
                    encoder: Optional[torch.nn.Module] = None,
                    cache_path: Path = PROFILE_CACHE) -> CostProfile:
    """system.profile=cache: reuse the stored profile of this setup if there is one, else measure
    and store it. fresh: always measure (and overwrite the stored one)."""
    key = profile_key(cfg, device)
    cache: Dict[str, Dict] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except json.JSONDecodeError:
            cache = {}
    if cfg.system.profile == "cache" and key in cache:
        prof = CostProfile(**cache[key])
        print(f"[System] Cost profile (cached): {prof}")
        return prof
    prof = profile_costs(cfg, model_fn, loader, device, encoder)
    cache[key] = asdict(prof)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True))
    print(f"[System] Cost profile (measured): {prof}")
    return prof


EMPTY_REPORT_BYTES = 4   # a vehicle with no data reports a count of zero (float32)


def payload_bytes(arrays: List[np.ndarray]) -> int:
    return int(sum(a.nbytes for a in arrays))


class SystemModel:
    """Per-vehicle speeds (seeded) and the duration/bytes of every job."""

    def __init__(self, sys_cfg, profile: CostProfile, num_vehicles: int, seed: int, *,
                 local_epochs: int, batch_size: int, recal_batches: int, bn_recalibration: bool,
                 bytes_down: int, bytes_up: int, signature_bytes: int = 0):
        self.cfg = sys_cfg
        self.profile = profile
        rng = np.random.default_rng(derive_seed(seed, 4000))
        spread = float(sys_cfg.speed_spread)
        self.slowdown = np.exp(rng.normal(0.0, spread, num_vehicles)) if spread > 0 else np.ones(num_vehicles)
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.recal_batches = recal_batches
        self.bn_recalibration = bn_recalibration
        self.bytes_down = bytes_down
        self.bytes_up = bytes_up
        self.signature_bytes = signature_bytes

    def transfer_s(self, nbytes: int, mbps: float) -> float:
        if nbytes <= 0:
            return 0.0
        return float(self.cfg.latency_s) + nbytes * 8.0 / (float(mbps) * 1e6)

    def job(self, vehicle: int, phase: int, samples: int, extra_signature_bytes: int = 0) -> Job:
        """extra_signature_bytes: per-job signature payload beyond mean + variance (label-aware
        mode: per-class statistics, which depend on the classes the vehicle holds)."""
        if samples <= 0:
            # A vehicle with no data in this phase only reports "nothing to contribute" (one float32
            # count): no model download, no training, no model upload.
            return Job(vehicle=vehicle, phase=phase, samples=0,
                       signature_s=self.transfer_s(EMPTY_REPORT_BYTES, self.cfg.bandwidth_up_mbps),
                       down_s=0.0, compute_s=0.0, up_s=0.0, bytes_down=0, bytes_up=EMPTY_REPORT_BYTES)
        f = float(self.slowdown[vehicle]) * float(self.cfg.compute_scale)
        p = self.profile
        sig_bytes = self.signature_bytes + int(extra_signature_bytes)
        sig_compute = f * p.signature_s * samples if self.signature_bytes else 0.0
        sig_up = self.transfer_s(sig_bytes, self.cfg.bandwidth_up_mbps)
        recal = min(samples, self.recal_batches * self.batch_size) if self.bn_recalibration else 0
        compute = f * (p.forward_s * recal + p.train_s * samples * self.local_epochs)
        return Job(
            vehicle=vehicle, phase=phase, samples=samples,
            signature_s=sig_compute + sig_up,
            down_s=self.transfer_s(self.bytes_down, self.cfg.bandwidth_down_mbps),
            compute_s=compute,
            up_s=self.transfer_s(self.bytes_up, self.cfg.bandwidth_up_mbps),
            bytes_down=self.bytes_down,
            bytes_up=self.bytes_up + sig_bytes,
        )

    def describe(self) -> Dict[str, float]:
        return {"slowdown_min": float(self.slowdown.min()), "slowdown_median": float(np.median(self.slowdown)),
                "slowdown_max": float(self.slowdown.max()), "bytes_down": self.bytes_down,
                "bytes_up": self.bytes_up, "signature_bytes": self.signature_bytes}

    def summary(self) -> Dict:
        return {"profile": asdict(self.profile), "system": {k: getattr(self.cfg, k) for k in (
                    "speed_spread", "compute_scale", "bandwidth_down_mbps", "bandwidth_up_mbps", "latency_s")},
                "slowdown": [float(x) for x in self.slowdown], **self.describe()}


def build_system_model(cfg, model_fn: Callable, train_loaders, device: torch.device, num_vehicles: int,
                       encoder: Optional[torch.nn.Module] = None, signature_dim: int = 0) -> SystemModel:
    """Profiles (or loads) the per-sample costs and builds the system model of this run."""
    loader = next(l for row in train_loaders for l in row if l is not None and len(l.dataset) > 0)
    profile = load_or_profile(cfg, model_fn, loader, device, encoder)
    model = model_fn()
    nbytes = payload_bytes([v.detach().cpu().numpy() for v in model.state_dict().values()])
    del model
    return SystemModel(
        cfg.system, profile, num_vehicles, cfg.seed,
        local_epochs=cfg.client.local_epochs, batch_size=cfg.client.batch_size,
        recal_batches=cfg.client.bn_recalibration_batches,
        bn_recalibration=cfg.client.bn_recalibration == "arrival",
        bytes_down=nbytes, bytes_up=nbytes,
        signature_bytes=2 * signature_dim * 4 if signature_dim else 0,  # float32 mean + variance
    )


def eval_schedule(budget: float, eval_every: float, num_phases: int) -> List[Tuple[float, Optional[int]]]:
    """Evaluation times of the simulated clock, in order: every eval_every seconds before the
    budget, plus the end of each phase but the last. The budget itself is not scheduled: the final
    evaluation runs there (and records the end of the last phase).
    Each entry is (time, phase that ends at that time or None); a periodic evaluation that falls
    on a phase end is merged into it."""
    events: Dict[float, Optional[int]] = {}
    k = 1
    while k * eval_every < budget - 1e-9:
        events[round(k * eval_every, 9)] = None
        k += 1
    for p in range(num_phases - 1):
        events[round(budget * (p + 1) / num_phases, 9)] = p
    return sorted(events.items())
