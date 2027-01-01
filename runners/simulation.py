"""
simulation.py  —  Orchestration of the AutoFL method, asynchronous or synchronous
=================================================================================
Orchestration only: Ray worker pool, clock (simulated discrete-event or wall), phase schedule,
dispatch loop, evaluation cadence and logging. Everything the RSU *decides* lives in core/ (RSUServer and its parts);
local vehicle training lives in core/training.py.

mode=async  every vehicle's upload is mixed in when it arrives (FedAsync), and its worker takes
            the next vehicle at once.
mode=sync   rounds: a set of vehicles is dispatched with the same model, the round lasts as long
            as its slowest job, and the round's uploads are averaged together (FedAvg; per context
            for the adapters). Simulated clock only.
Both modes share everything else: signatures and routing on arrival, local training, the system
model, the evaluator (routed / oracle / global with test-time BN re-estimation) and every metric,
so a comparison of the two isolates the schedule and the aggregation.
"""

import collections
import collections.abc
collections.Sequence = collections.abc.Sequence  # Compatibility shim for older Flower versions

import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import ray
import torch
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from core.scheduler import VehicleScheduler
from core.server import RSUServer
from core.sim_clock import build_system_model, eval_schedule
from core.training import compute_prototype, load_arrays, local_train, model_arrays, recalibrate_bn
from utils.config import scenario_schedule, to_plain_dict
from utils.evaluation import CLTracker, Evaluator
from utils.cl_metrics import AccuracyMatrix, context_quality, reuse_rate
from utils.run_log import RunLog, cl_rows, eval_rows, save_csv
from utils.seeding import derive_seed, seed_everything


# ──────────────────────────────────────────────────────────────────────────────
# Persistent Ray worker: one resident model per worker, any worker can serve any vehicle
# ──────────────────────────────────────────────────────────────────────────────

@ray.remote
class AsyncWorkerActor:
    def __init__(
        self,
        model_fn: Any,
        train_loaders_ref: Any,
        local_epochs: int,
        optimizer_cfg: Dict[str, Any],
        norm_mode: str,
        bn_recalibration: str,
        bn_recalibration_batches: int,
        compression_cfg: Dict[str, Any],
        upload_prototype: bool,
        seed: int,
        deterministic: bool = False,
        device_str: str = "cuda:0",
    ):
        seed_everything(seed, deterministic)
        self.seed = seed
        self.deterministic = deterministic
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.model = model_fn().to(self.device)
        self.train_loaders = (
            ray.get(train_loaders_ref) if isinstance(train_loaders_ref, ray.ObjectRef) else train_loaders_ref
        )
        self.local_epochs = local_epochs
        self.optimizer_cfg = optimizer_cfg
        self.norm_mode = norm_mode
        self.bn_recalibration = bn_recalibration
        self.bn_recalibration_batches = bn_recalibration_batches
        self.compression_cfg = compression_cfg
        self.upload_prototype = upload_prototype  # legacy context.signature=trained only

    def fit(self, vehicle: int, params: Any, current_phase: int, context: Optional[int] = None,
            job_seed: Optional[int] = None, sleeps: Optional[Tuple[float, float, float]] = None
            ) -> Tuple[int, FitRes, int]:
        """One vehicle job. job_seed: RNG stream of this job (data order), so a job's result does
        not depend on which worker runs it. sleeps (wall clock only): (before download, after
        upload, slowdown factor): the system model's network time and vehicle slowdown, slept."""
        if job_seed is not None:
            seed_everything(job_seed, self.deterministic)
        start_time = time.time()
        loader = self.train_loaders[vehicle][current_phase]

        if sleeps is not None:
            time.sleep(sleeps[0])  # signature + download
        if loader is None:
            # No data in this phase: nothing to train or upload (the server records no update)
            if sleeps is not None:
                time.sleep(sleeps[1])
            return vehicle, FitRes(status=Status(code=Code.OK, message="no data"), parameters=params,
                                   num_examples=0, metrics={"client_id": str(vehicle), "compute_time": 0.0,
                                                            "training_time": time.time() - start_time}), current_phase
        load_arrays(self.model, parameters_to_ndarrays(params))
        t_compute = time.time()
        if self.bn_recalibration == "arrival":
            recalibrate_bn(self.model, loader, self.device, self.bn_recalibration_batches)
        avg_loss = local_train(self.model, loader, self.local_epochs, self.optimizer_cfg, self.device, self.norm_mode)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        prototype = (compute_prototype(self.model, loader, self.device, self.compression_cfg)
                     if self.upload_prototype else None)
        compute_s = time.time() - t_compute
        if sleeps is not None:
            # slower vehicle: stretch the measured compute by its slowdown (a faster one cannot
            # be sped up on real hardware), then the upload
            time.sleep(max(sleeps[2] - 1.0, 0.0) * compute_s + sleeps[1])

        new_params = model_arrays(self.model)
        self.model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        metrics = {
            "loss": avg_loss,
            "training_time": time.time() - start_time,
            "compute_time": compute_s,
            "client_id": str(vehicle),
        }
        if context is not None:
            metrics["context"] = int(context)
        if prototype is not None:
            metrics["prototype"] = json.dumps(prototype.tolist())

        fit_res = FitRes(
            status=Status(code=Code.OK, message="Success"),
            parameters=ndarrays_to_parameters(new_params),
            num_examples=len(loader.dataset),
            metrics=metrics,
        )
        return vehicle, fit_res, current_phase


# ──────────────────────────────────────────────────────────────────────────────
# Logging helpers
# ──────────────────────────────────────────────────────────────────────────────

def format_assignment_matrix(contexts: List[int], matrix: np.ndarray) -> str:
    """Context x phase table of training uploads (rows: contexts, columns: phases)."""
    if not contexts:
        return "  [Assignments] (no context assignments yet)"
    header = "  [Assignments] ctx \\ true ctx " + " ".join(f"{p:>6}" for p in range(matrix.shape[1]))
    rows = [f"  [Assignments] {c:>14} " + " ".join(f"{n:>6}" for n in row) for c, row in zip(contexts, matrix)]
    return "\n".join([header] + rows)


def assignment_rows(contexts: List[int], matrix: np.ndarray) -> List[List[int]]:
    """Long form of the context x phase upload matrix: [context, phase, uploads]."""
    return [[int(c), int(p), int(matrix[i, p])] for i, c in enumerate(contexts) for p in range(matrix.shape[1])]


def accuracy_matrix_rows(matrices: Dict[str, Any], num_contexts: int) -> Tuple[List[str], List[List[Any]]]:
    """Long table of every mode's accuracy matrix: one row per (mode, end of phase i); columns = true contexts."""
    cols = ["mode", "after_phase"] + [f"phase_{p}" for p in range(num_contexts)]
    return cols, [[mode] + row for mode, m in matrices.items() for row in m.table()]


def format_accuracy_matrix(matrices: Dict[str, Any], primary: str) -> str:
    m = matrices[primary]
    if not m.rows:
        return "  [Accuracy matrix] (no phase ended)"
    lines = [f"  [Accuracy matrix: {primary}] row = end of phase i, column = test data of phase j"]
    for row in m.table():
        lines.append(f"  [Accuracy matrix] after phase {int(row[0])}: " + " ".join(f"{a:.3f}" for a in row[1:]))
    met = m.metrics()
    lines.append("  [Accuracy matrix] " + ", ".join(f"{k} {v:+.4f}" if k != "acc" else f"{k} {v:.4f}"
                                                  for k, v in met.items()))
    return "\n".join(lines)


ROUTING_COLUMNS = ["phase", "vehicle", "size", "routed", "hit", "strict_hit", "stat", "margin", "accuracy"]


def routing_rows(records: List[Dict[str, Any]]) -> List[List[Any]]:
    return [[r[c] for c in ROUTING_COLUMNS] for r in records]


def format_routing_summary(records: List[Dict[str, Any]], train_stats: Dict[str, float]) -> str:
    """Test-vehicle routing (true phase x routed context) and statistic diagnostics."""
    if not records:
        return "  [Routing] (no routed evaluation)"
    phases = sorted({r["phase"] for r in records})
    contexts = sorted({r["routed"] for r in records if r["routed"] is not None})
    lines = ["  [Routing] phase \\ routed ctx " + " ".join(f"{c:>5}" for c in contexts)]
    for p in phases:
        row = [sum(1 for r in records if r["phase"] == p and r["routed"] == c) for c in contexts]
        lines.append(f"  [Routing] {p:>19} " + " ".join(f"{n:>5}" for n in row))
    stats = [r["stat"] for r in records if np.isfinite(r["stat"])]
    parts = [f"test vehicles: statistic to routed ctx {np.mean(stats):.3f}" if stats else "test vehicles: -"]
    if "upload_stat_merged_mean" in train_stats:
        parts.append(f"| train uploads merged at {train_stats['upload_stat_merged_mean']:.3f}")
    if "upload_stat_opened_mean" in train_stats:
        parts.append(f"opened new ctx at {train_stats['upload_stat_opened_mean']:.3f}")
    lines.append("  [Routing] " + " ".join(parts))
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Main simulation entrypoint
# ──────────────────────────────────────────────────────────────────────────────

def build_signatures(cfg, train_loaders, test_loaders, device, comp_dict):
    """Fixed-encoder signatures of every (vehicle, phase) training set (un-augmented), the
    function that turns test-vehicle images into signatures for the evaluator, and the encoder."""
    from core.signature import ContextEncoder, SignatureMaker, clean_transform, root_dataset
    from utils.prototypes import unpack_batch

    encoder = ContextEncoder(cfg.runtime.in_channels, cfg.runtime.input_size).to(device)
    maker = SignatureMaker(comp_dict, normalize=cfg.context.prototype.normalize)
    clean_tf = root_dataset(test_loaders[0].dataset).transform
    batch = cfg.eval.batch_size
    la_cfg = cfg.context.label_aware
    label_aware = bool(la_cfg.enabled)
    signatures = []
    t0 = time.time()
    first = next(l for row in train_loaders for l in row if l is not None)
    with clean_transform(first.dataset, clean_tf):
        for loaders in train_loaders:
            row = []
            for loader in loaders:
                ds = loader.dataset if loader is not None else None
                if ds is None or len(ds) < 2:
                    row.append(None)
                    continue
                dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False)
                if label_aware:
                    # per-class statistics need the vehicle's labels (they never leave the vehicle;
                    # only per-class counts, means and variances do)
                    feats, labels = [], []
                    for b in dl:
                        x, y = unpack_batch(b, device)
                        feats.append(encoder.features([x], device))
                        labels.append(y.cpu().numpy())
                    row.append(maker(np.concatenate(feats), np.concatenate(labels), la_cfg.min_class_count))
                else:
                    row.append(maker(encoder.features(dl, device)))
            signatures.append(row)
    print(f"[Signatures] fixed-encoder signatures for {len(signatures)} vehicles x {len(signatures[0])} phases "
          f"({time.time() - t0:.1f}s, dim {len(signatures[0][0].mu) if signatures[0][0] is not None else '?'})")

    def signature_fn(images):
        return maker(encoder.features(images.split(batch), device))

    return signatures, signature_fn, encoder


UPLOAD_COLUMNS = ["upload", "sim_time", "wall_time", "vehicle", "phase", "true_context", "context", "stat", "opened_new",
                  "staleness_base", "staleness_adapter", "job_s"]


def run_simulation(
    cfg,
    model_fn,
    train_loaders,
    test_loaders,
    global_test_loaders,
    device,
    wandb_enabled,
    run_dir: Optional[Path] = None,
):
    num_vehicles = len(train_loaders)
    num_phases = cfg.scenario.num_phases
    schedule = scenario_schedule(cfg)          # true context of each phase (scoring only)
    n_true = max(schedule) + 1
    comp_dict = to_plain_dict(cfg.context.prototype.compression)
    acfg = cfg.asynchronous
    sync = cfg.mode == "sync"
    simulated = acfg.clock == "simulated"   # sync: always (validated)

    phase_total_samples = [
        sum(len(loaders[p].dataset) for loaders in train_loaders if loaders[p] is not None)
        for p in range(num_phases)
    ]
    phase_vehicles = [   # vehicles with data in each phase (relative sample weighting)
        sum(1 for loaders in train_loaders if loaders[p] is not None and len(loaders[p].dataset) > 0)
        for p in range(num_phases)
    ]

    def samples(vehicle: int, phase: int) -> int:
        loader = train_loaders[vehicle][phase]
        return len(loader.dataset) if loader is not None else 0

    # ── Vehicle data signatures (context.signature=pretrained) ────────────────
    # The context encoder is fixed and a vehicle's data within a phase is fixed, so each
    # (vehicle, phase) signature is computed once here: identical to computing it on every
    # arrival. Its cost is charged to the vehicle's job by the system model.
    on_arrival = cfg.context.signature == "pretrained"
    vehicle_signatures, signature_fn, encoder = None, None, None
    if on_arrival:
        vehicle_signatures, signature_fn, encoder = build_signatures(
            cfg, train_loaders, global_test_loaders, device, comp_dict)
    sig_dim = next((len(s.mu) for row in (vehicle_signatures or []) for s in row if s is not None), 0)

    def class_bytes(vehicle: int, phase: int) -> int:
        """Label-aware mode: per-class statistics uploaded with the signature (float32 count, mean
        and variance per class)."""
        sig = vehicle_signatures[vehicle][phase] if vehicle_signatures else None
        return 0 if sig is None or not sig.classes else len(sig.classes) * (2 * sig_dim + 1) * 4

    # ── Vehicle system model (both clocks) ────────────────────────────────────
    system = build_system_model(cfg, model_fn, train_loaders, device, num_vehicles,
                                encoder=encoder, signature_dim=sig_dim)
    d = system.describe()
    print(f"[System] clock={acfg.clock} | budget {acfg.budget:g}s, eval every {acfg.eval_every:g}s | "
          f"staleness in {acfg.staleness} | vehicle slowdown {d['slowdown_min']:.2f}-{d['slowdown_max']:.2f} "
          f"(median {d['slowdown_median']:.2f}) x compute_scale {cfg.system.compute_scale:g} | "
          f"payload down {d['bytes_down'] / 1e6:.1f} MB, up {d['bytes_up'] / 1e6:.1f} MB "
          f"+ signature {d['signature_bytes']} B")
    if run_dir is not None:
        (Path(run_dir) / "system.json").write_text(json.dumps(system.summary(), indent=2))

    # ── RSU state (method) ────────────────────────────────────────────────────
    global_model = model_fn().to(device)
    server = RSUServer(cfg, global_model, num_vehicles, phase_total_samples, phase_vehicles=phase_vehicles)
    scheduler = VehicleScheduler(cfg.scheduler.strategy, num_vehicles, cfg.scheduler.temperature)
    print(f"[Scheduler] Client selection strategy: {cfg.scheduler.strategy}")

    # ── Evaluation ────────────────────────────────────────────────────────────
    eval_dict = {**to_plain_dict(cfg.eval), "seed": cfg.seed}
    evaluator = Evaluator(global_model, global_test_loaders, device, eval_dict, comp_dict,
                          bn_recalibration=cfg.client.bn_recalibration, signature_fn=signature_fn)
    cl_trackers = {mode: CLTracker(n_true) for mode in evaluator.modes}
    matrices = {mode: AccuracyMatrix(schedule) for mode in evaluator.modes}   # rows at phase ends
    print(f"[Eval] Routing modes: {evaluator.modes} | primary: {evaluator.primary} "
          f"| test vehicle size: {evaluator.vehicle_size} | BN recalibration: {evaluator.bn_recalibration} "
          f"| oracle ensemble: {evaluator.oracle_ensemble}")

    runlog = RunLog(run_dir, wandb_enabled)

    def context_row() -> Dict[str, float]:
        contexts, matrix = server.assignment_matrix()
        counts = {(c, p): int(matrix[i, p]) for i, c in enumerate(contexts) for p in range(matrix.shape[1])}
        return {"context/total": float(server.num_contexts),
                **{f"context/{k}": v for k, v in server.upload_distance_stats().items()},
                **{f"context/{k}": v for k, v in context_quality(counts).items()},
                **reuse_row(),
                # label-aware consolidation: contexts merged into another so far
                **({"context/merges": float(len(server.contexts.merge_log))}
                   if cfg.context.label_aware.enabled else {})}

    def reuse_row() -> Dict[str, float]:
        # contexts merged later (label-aware consolidation) count as their survivor
        rate = reuse_rate([(r[4], r[5], server.contexts.resolve(r[6])) for r in upload_rows
                           if r[6] is not None and r[6] >= 0])
        return {} if rate is None else {"context/reuse_rate": rate}

    def comm_row() -> Dict[str, float]:
        row = {"comm/bytes_down": float(stats["bytes_down"]), "comm/bytes_up": float(stats["bytes_up"])}
        if server.update_count:
            row["comm/mb_per_upload"] = (stats["bytes_down"] + stats["bytes_up"]) / 1e6 / server.update_count
        return row

    # ── Ray worker pool ───────────────────────────────────────────────────────
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)

    max_workers = acfg.max_workers
    if not max_workers:
        total_cpus = ray.cluster_resources().get("CPU", 1.0)
        max_workers = max(1, int(total_cpus // (cfg.resources.num_cpus or 1.0)))
        print(f"[Ray] Auto-detected hardware concurrency limit: {max_workers} active tasks")

    print(f"\nDeploying pool of {max_workers} persistent Worker Actors to the Ray cluster...")
    train_loaders_ref = ray.put(train_loaders)
    workers = [
        AsyncWorkerActor.options(num_cpus=cfg.resources.num_cpus, num_gpus=cfg.resources.num_gpus).remote(
            model_fn=model_fn,
            train_loaders_ref=train_loaders_ref,
            local_epochs=cfg.client.local_epochs,
            optimizer_cfg=to_plain_dict(cfg.client.optimizer),
            norm_mode=cfg.client.norm_mode,
            bn_recalibration=cfg.client.bn_recalibration,
            bn_recalibration_batches=cfg.client.bn_recalibration_batches,
            compression_cfg=comp_dict,
            upload_prototype=not on_arrival,
            seed=derive_seed(cfg.seed, 1000 + worker_id),
            deterministic=cfg.deterministic,
            device_str=str(device),
        )
        for worker_id in range(max_workers)
    ]

    # ── Clock ─────────────────────────────────────────────────────────────────
    # Both clocks count seconds on the same scale ("clock seconds"): simulated seconds, or real
    # seconds x compute_scale (the wall clock replays the system model compressed by compute_scale).
    budget, eval_every = float(acfg.budget), float(acfg.eval_every)
    phase_duration = budget / num_phases
    scale = float(cfg.system.compute_scale)
    wall = {"start": time.time(), "paused": 0.0}   # real time, evaluation excluded

    def wall_elapsed() -> float:
        return time.time() - wall["start"] - wall["paused"]

    def phase_at(t: float) -> int:
        return min(int(t / phase_duration), num_phases - 1)

    # ── Bookkeeping ───────────────────────────────────────────────────────────
    stats = {"bytes_down": 0, "bytes_up": 0}
    window: Dict[str, List[float]] = {"loss": [], "st_base": [], "st_adapter": []}   # since last evaluation
    all_staleness: Dict[str, List[float]] = {"base": [], "adapter": []}
    upload_rows: List[List[Any]] = []
    in_flight: Dict[Any, Dict[str, Any]] = {}    # task -> job record
    job_counter = [0]
    current = {"phase": 0, "eval": 0}

    def dispatch(worker, vehicle: int, now: float) -> None:
        phase = phase_at(now)
        if phase > current["phase"]:
            print(f"\n{'='*50}\n[Server] SHIFTING PHASE: Transitioning to Phase {phase} at t={now:.1f}s\n{'='*50}\n")
            current["phase"] = phase
        params, ctx = server.dispatch(vehicle, vehicle_signatures[vehicle][phase] if on_arrival else None)
        job = system.job(vehicle, phase, samples(vehicle, phase), class_bytes(vehicle, phase))
        sleeps = None if simulated else ((job.signature_s + job.down_s) / scale, job.up_s / scale,
                                         float(system.slowdown[vehicle]))
        job_counter[0] += 1
        task = worker.fit.remote(vehicle, params, phase, context=ctx,
                                 job_seed=derive_seed(cfg.seed, 5000, job_counter[0]), sleeps=sleeps)
        stats["bytes_down"] += job.bytes_down
        in_flight[task] = {"worker": worker, "vehicle": vehicle, "phase": phase, "job": job,
                           "t_dispatch": now, "finish": now + job.total_s}

    def apply(task, now: float) -> None:
        rec = in_flight.pop(task)
        vehicle = rec["vehicle"]
        try:
            vehicle, fit_res, returned_phase = ray.get(task)
            server.handle_update(vehicle, fit_res, returned_phase, elapsed=now - rec["t_dispatch"],
                                 truth=schedule[returned_phase])
            scheduler.release(vehicle, fit_res.num_examples, fit_res.metrics.get("loss", 1.0))
            stats["bytes_up"] += rec["job"].bytes_up
            up = server.last_upload
            if up.get("empty"):
                # no data in this phase: no update, not an upload (counted in train/empty_jobs)
                print(f"[Phase: {returned_phase}] [t={now:.1f}s] Vehicle {vehicle} had no data "
                      f"(empty job {rec['job'].total_s:.2f}s)")
                return
            if "loss" in fit_res.metrics:
                window["loss"].append(float(fit_res.metrics["loss"]))
            if "staleness_base" in up:
                window["st_base"].append(up["staleness_base"])
                window["st_adapter"].append(up["staleness_adapter"])
                all_staleness["base"].append(up["staleness_base"])
                all_staleness["adapter"].append(up["staleness_adapter"])
            upload_rows.append([server.update_count, round(now, 6), round(wall_elapsed(), 3), vehicle,
                                returned_phase, schedule[returned_phase], up.get("context"), up.get("stat"), int(up.get("opened_new", False)),
                                up.get("staleness_base"), up.get("staleness_adapter"),
                                round(rec["job"].total_s, 6)])
            print(f"[Phase: {returned_phase}] [t={now:.1f}s] Vehicle {vehicle} completed "
                  f"(loss: {fit_res.metrics.get('loss', 0):.4f}, job {rec['job'].total_s:.1f}s, "
                  f"staleness {up.get('staleness_base', float('nan')):g}/{up.get('staleness_adapter', float('nan')):g})")
        except Exception as e:
            print(f"[Error] Vehicle {vehicle} failed: {e}")
            traceback.print_exc()
            server.abandon(vehicle)
            scheduler.release(vehicle)

    def log_eval(clock_t: float, phase_end: Optional[int] = None) -> None:
        """One evaluation at clock time clock_t; phase_end = p also records row p of the accuracy
        matrices (the evaluation at the end of phase p)."""
        current["eval"] += 1
        t_eval = time.time()
        results = evaluator.evaluate(server.snapshot())
        eval_s = time.time() - t_eval
        wall["paused"] += eval_s
        # phase = newest phase a vehicle has been dispatched in (as before: phases start with a dispatch)
        row = eval_rows(results, evaluator.primary, cl_trackers, schedule[current["phase"]], n_true)
        if phase_end is not None:
            row.update(cl_rows(matrices, phase_end, results, evaluator.primary))
        row.update({
            "train/uploads": float(server.update_count),
            "train/empty_jobs": float(server.empty_jobs),
            "train/sim_time": clock_t,
            "train/wall_time": wall_elapsed(),
            "train/phase": float(current["phase"]),
            "eval/time_s": eval_s,
            **comm_row(),
            **context_row(),
        })
        if window["loss"]:
            row["train/loss"] = float(np.mean(window["loss"]))
        if window["st_base"]:
            row["train/staleness_base_mean"] = float(np.mean(window["st_base"]))
            row["train/staleness_adapter_mean"] = float(np.mean(window["st_adapter"]))
        for v in window.values():
            v.clear()
        runlog.log(row, step=current["eval"])

        contexts, matrix = server.assignment_matrix()
        mode_summary = " | ".join(
            f"{m}: acc {row[f'eval/{m}/accuracy']:.4f}"
            + (f", hit rate {row['routing/hit_rate']:.2f}" if m == "routed" and "routing/hit_rate" in row else "")
            for m in evaluator.modes
        )
        print(
            f"\n[t={clock_t:.1f}s | wall {row['train/wall_time']:.1f}s] Evaluation {current['eval']} "
            f"(eval took {eval_s:.1f}s): [{evaluator.primary}] Accuracy: {row['eval/accuracy']:.4f}, "
            + (f"| end of phase {phase_end}: ACC {row['cl/acc']:.4f}"
               + (f", BWT {row['cl/bwt']:+.4f}, forgetting {row['cl/forgetting']:.4f} " if "cl/bwt" in row else " ")
               if phase_end is not None else "")
            + (f"| train loss {row['train/loss']:.4f} " if "train/loss" in row else "")
            + f"| uploads {server.update_count} | Contexts: {server.num_contexts}\n  [Eval] {mode_summary}"
        )
        print(format_assignment_matrix(contexts, matrix))
        if "routed" in evaluator.modes:
            print(format_routing_summary(evaluator.last_routing, server.upload_distance_stats()))
        print(f"  [Scheduler Health] {len(scheduler.seen)} out of {num_vehicles} total vehicles have participated so far.\n")

    # Evaluation 0: the initial model, before any training
    runlog.log({**eval_rows(evaluator.evaluate(server.snapshot()), evaluator.primary, None, None, n_true),
                "train/uploads": 0.0, "train/empty_jobs": 0.0, "train/sim_time": 0.0, "train/wall_time": 0.0, "train/phase": 0.0,
                "comm/bytes_down": 0.0, "comm/bytes_up": 0.0, **context_row()}, step=0)

    # ── Initial dispatch ──────────────────────────────────────────────────────
    wall["start"] = time.time()
    for worker in ([] if sync else workers):
        if not scheduler.has_available():
            break
        vehicle = scheduler.next()
        print(f"  [Scheduler] Init Dispatch -> Assigned Vehicle {vehicle} to a generic worker.")
        dispatch(worker, vehicle, 0.0)

    def handoff(worker, finished_vehicle: int, now: float) -> None:
        if now < budget and scheduler.has_available():
            next_vehicle = scheduler.next()
            print(f"  [Scheduler] Handoff: Vehicle {finished_vehicle} finished -> Dispatched Vehicle "
                  f"{next_vehicle} to the freed worker. (Unique vehicles seen: {len(scheduler.seen)}/{num_vehicles})")
            dispatch(worker, next_vehicle, now)

    # Evaluation schedule: every eval_every clock seconds, plus the end of each phase but the last
    # (the last phase ends with the run; the final evaluation records it)
    eval_plan = eval_schedule(budget, eval_every, num_phases)
    ends = [budget * (p + 1) / num_phases for p in range(num_phases - 1)]
    next_end = [0]

    def run_due(limit: float) -> None:
        """Simulated clock: every scheduled evaluation with time <= limit, in time order."""
        while eval_plan and eval_plan[0][0] <= limit + 1e-9:
            t, phase_end = eval_plan.pop(0)
            log_eval(t, phase_end)

    # vehicles per round = vehicles in flight in async (the RSU's capacity), unless set
    num_select = min(num_vehicles, cfg.synchronous.vehicles_per_round or max_workers)
    round_counter = [0]

    def sync_round(now: float) -> Optional[float]:
        """One synchronous round dispatched at clock time `now`. Returns its end time, or None if
        it would end after the budget (then it is not started)."""
        phase = phase_at(now)
        vehicles = [scheduler.next() for _ in range(min(num_select, len(scheduler.available)))]
        jobs = [system.job(v, phase, samples(v, phase), class_bytes(v, phase)) for v in vehicles]
        end = now + max(j.total_s for j in jobs)
        if end > budget + 1e-9:
            for v in vehicles:
                scheduler.release(v)
            return None
        if phase > current["phase"]:
            print(f"\n{'='*50}\n[Server] SHIFTING PHASE: Transitioning to Phase {phase} at t={now:.1f}s\n{'='*50}\n")
            current["phase"] = phase
        round_counter[0] += 1
        print(f"[Round {round_counter[0]}] t={now:.1f}s -> {end:.1f}s | phase {phase} | vehicles {vehicles}")
        tasks = []
        for i, (v, job) in enumerate(zip(vehicles, jobs)):
            params, ctx = server.dispatch(v, vehicle_signatures[v][phase] if on_arrival else None)
            job_counter[0] += 1
            tasks.append(workers[i % len(workers)].fit.remote(
                v, params, phase, context=ctx, job_seed=derive_seed(cfg.seed, 5000, job_counter[0])))
            stats["bytes_down"] += job.bytes_down
        run_due(end)                      # evaluations before the round ends see the state before it
        results = ray.get(tasks)
        records = server.aggregate_round([(v, fr, ph, schedule[ph]) for v, fr, ph in results])
        for (v, fit_res, ph), job, up in zip(results, jobs, records):
            stats["bytes_up"] += job.bytes_up
            scheduler.release(v, fit_res.num_examples, fit_res.metrics.get("loss", 1.0))
            if up.get("empty"):
                continue
            if "loss" in fit_res.metrics:
                window["loss"].append(float(fit_res.metrics["loss"]))
            for part in ("base", "adapter"):
                window[f"st_{part}"].append(up[f"staleness_{part}"])
                all_staleness[part].append(up[f"staleness_{part}"])
            upload_rows.append([len(upload_rows) + 1, round(end, 6), round(wall_elapsed(), 3), v, ph,
                                schedule[ph], up["context"], up["stat"], int(up["opened_new"]),
                                0.0, 0.0, round(job.total_s, 6)])
        return end

    if sync:
        # ── Synchronous rounds on the simulated clock ──────────────────────────
        # Each round: select vehicles, route each on arrival, train them in parallel with the same
        # model; the round ends when its slowest job does (simulated time); evaluations due before
        # that see the state before the round; then the round's uploads are averaged. A round that
        # could not finish within the budget is not started.
        now = 0.0
        while scheduler.has_available():
            end = sync_round(now)
            if end is None:
                break
            now = end
        run_due(budget)
        end_clock = budget
    elif simulated:
        # ── Discrete-event loop: always apply the job with the earliest simulated finish ──
        # Ray keeps training every in-flight job in parallel; the runner waits for the one that
        # finishes first in simulated time, applies it, and dispatches the next vehicle at that
        # simulated moment with the server state of that moment.
        while in_flight:
            task = min(in_flight, key=lambda k: (in_flight[k]["finish"], in_flight[k]["vehicle"]))
            finish = in_flight[task]["finish"]
            if finish > budget:
                break
            run_due(finish)
            worker, vehicle = in_flight[task]["worker"], in_flight[task]["vehicle"]
            apply(task, finish)
            handoff(worker, vehicle, finish)
        run_due(budget)
        end_clock = budget
    else:
        # ── Wall clock: apply jobs in the order Ray finishes them ──────────────
        next_wall_eval = eval_every
        while in_flight and wall_elapsed() * scale < budget:
            ready, _ = ray.wait(list(in_flight.keys()), num_returns=1, timeout=0.1)
            for task in ready:
                worker, vehicle = in_flight[task]["worker"], in_flight[task]["vehicle"]
                now = wall_elapsed() * scale
                apply(task, now)
                handoff(worker, vehicle, now)
            now = wall_elapsed() * scale
            if next_end[0] < len(ends) and now >= ends[next_end[0]]:
                log_eval(now, next_end[0])
                next_end[0] += 1
                next_wall_eval = wall_elapsed() * scale + eval_every
            elif now >= next_wall_eval:
                log_eval(now)
                next_wall_eval = wall_elapsed() * scale + eval_every
        end_clock = min(wall_elapsed() * scale, budget)
    print(f"\n[Clock] training ended at t={end_clock:.1f}s (wall {wall_elapsed():.1f}s); "
          f"{len(in_flight)} jobs still in flight are discarded")

    # ── Teardown ──────────────────────────────────────────────────────────────
    for worker in workers:
        ray.kill(worker)
    ray.shutdown()

    # ── Final evaluation + records ────────────────────────────────────────────
    final_results = evaluator.evaluate(server.snapshot())
    final_row = eval_rows(final_results, evaluator.primary, cl_trackers, schedule[current["phase"]], n_true)
    final_row.update(cl_rows(matrices, current["phase"], final_results, evaluator.primary))
    final_row.update({
        "train/uploads": float(server.update_count),
        "train/empty_jobs": float(server.empty_jobs),
        "train/sim_time": end_clock,
        "train/wall_time": wall_elapsed(),
        **comm_row(),
        **context_row(),
    })
    if all_staleness["base"]:
        for part in ("base", "adapter"):
            vals = np.array(all_staleness[part])
            final_row[f"train/staleness_{part}_mean"] = float(vals.mean())
            final_row[f"train/staleness_{part}_max"] = float(vals.max())
    runlog.log(final_row, step=current["eval"] + 1)   # the final state is also the last row of metrics.csv
    out = runlog.final(final_row)

    contexts, matrix = server.assignment_matrix()
    print("\n[Final] Context x phase assignments (training uploads):")
    print(format_assignment_matrix(contexts, matrix))
    if "routed" in evaluator.modes:
        print(format_routing_summary(evaluator.last_routing, server.upload_distance_stats()))
    runlog.table("context/assignments", ["context", "phase", "uploads"], assignment_rows(contexts, matrix))
    runlog.table("routing/test_vehicles", ROUTING_COLUMNS, routing_rows(evaluator.last_routing))
    matrix_cols, matrix_rows = accuracy_matrix_rows(matrices, n_true)
    runlog.table("cl/accuracy_matrix", matrix_cols, matrix_rows)
    print(format_accuracy_matrix(matrices, evaluator.primary))
    if run_dir is not None:
        save_csv(Path(run_dir) / "accuracy_matrix.csv", matrix_cols, matrix_rows)
        save_csv(Path(run_dir) / "context_phase_assignments.csv",
                 ["context"] + [f"phase_{p}" for p in range(matrix.shape[1])],
                 [[int(c)] + [int(n) for n in r] for c, r in zip(contexts, matrix)])
        save_csv(Path(run_dir) / "routing_test_vehicles.csv", ROUTING_COLUMNS, routing_rows(evaluator.last_routing))
        save_csv(Path(run_dir) / "upload_log.csv", UPLOAD_COLUMNS, upload_rows)
    return out
