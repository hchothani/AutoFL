"""
async_runner.py  —  Asynchronous orchestration of the AutoFL method
====================================================================
Orchestration only: Ray worker pool, wall-clock phase schedule, dispatch loop, evaluation
cadence and logging. Everything the RSU *decides* lives in core/ (RSUServer and its parts);
local vehicle training lives in core/training.py.
"""

import collections
import collections.abc
collections.Sequence = collections.abc.Sequence  # Compatibility shim for older Flower versions

import json
import random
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
from core.training import compute_prototype, load_arrays, local_train, model_arrays, recalibrate_bn
from utils.config import to_plain_dict
from utils.evaluation import CLTracker, Evaluator
from utils.run_log import RunLog, eval_rows, save_csv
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
        delay_cfg: Dict[str, Any],
        compression_cfg: Dict[str, Any],
        upload_prototype: bool,
        seed: int,
        deterministic: bool = False,
        device_str: str = "cuda:0",
    ):
        seed_everything(seed, deterministic)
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
        self.simulate_delay = bool(delay_cfg["enabled"])
        self.min_delay = float(delay_cfg["min"])
        self.max_delay = float(delay_cfg["max"])
        self.compression_cfg = compression_cfg
        self.upload_prototype = upload_prototype  # legacy context.signature=trained only

    def _delay(self) -> None:
        if self.simulate_delay:
            time.sleep(random.uniform(self.min_delay / 2, self.max_delay / 2))

    def fit(self, vehicle: int, params: Any, start_timestamp: float, current_phase: int,
            context: Optional[int] = None) -> Tuple[int, FitRes, int]:
        start_time = time.time()
        loader = self.train_loaders[vehicle][current_phase]

        self._delay()  # download
        load_arrays(self.model, parameters_to_ndarrays(params))
        if self.bn_recalibration == "arrival":
            recalibrate_bn(self.model, loader, self.device, self.bn_recalibration_batches)
        avg_loss = local_train(self.model, loader, self.local_epochs, self.optimizer_cfg, self.device, self.norm_mode)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        prototype = (compute_prototype(self.model, loader, self.device, self.compression_cfg)
                     if self.upload_prototype else None)
        self._delay()  # upload

        new_params = model_arrays(self.model)
        self.model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        metrics = {
            "loss": avg_loss,
            "training_time": time.time() - start_time,
            "start_timestamp": start_timestamp,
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
    header = "  [Assignments] ctx \\ phase " + " ".join(f"{p:>6}" for p in range(matrix.shape[1]))
    rows = [f"  [Assignments] {c:>14} " + " ".join(f"{n:>6}" for n in row) for c, row in zip(contexts, matrix)]
    return "\n".join([header] + rows)


def assignment_rows(contexts: List[int], matrix: np.ndarray) -> List[List[int]]:
    """Long form of the context x phase upload matrix: [context, phase, uploads]."""
    return [[int(c), int(p), int(matrix[i, p])] for i, c in enumerate(contexts) for p in range(matrix.shape[1])]


ROUTING_COLUMNS = ["phase", "vehicle", "size", "routed", "hit", "stat", "margin", "accuracy"]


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
    """Fixed-encoder signatures of every (vehicle, phase) training set (un-augmented), and the
    function that turns test-vehicle images into signatures for the evaluator."""
    from core.signature import ContextEncoder, SignatureMaker, clean_transform, root_dataset

    encoder = ContextEncoder(cfg.runtime.in_channels, cfg.runtime.input_size).to(device)
    maker = SignatureMaker(comp_dict, normalize=cfg.context.prototype.normalize)
    clean_tf = root_dataset(test_loaders[0].dataset).transform
    batch = cfg.eval.batch_size
    signatures = []
    t0 = time.time()
    with clean_transform(train_loaders[0][0].dataset, clean_tf):
        for loaders in train_loaders:
            row = []
            for loader in loaders:
                ds = loader.dataset if loader is not None else None
                if ds is None or len(ds) < 2:
                    row.append(None)
                    continue
                feats = encoder.features(torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False), device)
                row.append(maker(feats))
            signatures.append(row)
    print(f"[Signatures] fixed-encoder signatures for {len(signatures)} vehicles x {len(signatures[0])} phases "
          f"({time.time() - t0:.1f}s, dim {len(signatures[0][0].mu) if signatures[0][0] is not None else '?'})")

    def signature_fn(images):
        return maker(encoder.features(images.split(batch), device))

    return signatures, signature_fn


def run_async_simulation(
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
    comp_dict = to_plain_dict(cfg.context.prototype.compression)

    phase_total_samples = [
        sum(len(loaders[p].dataset) for loaders in train_loaders if loaders[p] is not None)
        for p in range(num_phases)
    ]

    # ── Vehicle data signatures (context.signature=pretrained) ────────────────
    # The context encoder is fixed and a vehicle's data within a phase is fixed, so each
    # (vehicle, phase) signature is computed once here: identical to computing it on every
    # arrival (a ~0.1-0.5 s forward pass, not charged to the training clock).
    on_arrival = cfg.context.signature == "pretrained"
    vehicle_signatures, signature_fn = None, None
    if on_arrival:
        vehicle_signatures, signature_fn = build_signatures(cfg, train_loaders, global_test_loaders, device, comp_dict)

    # ── RSU state (method) ────────────────────────────────────────────────────
    global_model = model_fn().to(device)
    server = RSUServer(cfg, global_model, num_vehicles, phase_total_samples)
    scheduler = VehicleScheduler(cfg.scheduler.strategy, num_vehicles, cfg.scheduler.temperature)
    print(f"[Scheduler] Client selection strategy: {cfg.scheduler.strategy}")

    # ── Evaluation ────────────────────────────────────────────────────────────
    eval_dict = {**to_plain_dict(cfg.eval), "seed": cfg.seed}
    evaluator = Evaluator(global_model, global_test_loaders, device, eval_dict, comp_dict,
                          bn_recalibration=cfg.client.bn_recalibration, signature_fn=signature_fn)
    cl_trackers = {mode: CLTracker(num_phases) for mode in evaluator.modes}
    print(f"[Eval] Routing modes: {evaluator.modes} | primary: {evaluator.primary} "
          f"| test vehicle size: {evaluator.vehicle_size} | BN recalibration: {evaluator.bn_recalibration} "
          f"| oracle ensemble: {evaluator.oracle_ensemble}")

    runlog = RunLog(run_dir, wandb_enabled)

    def context_row() -> Dict[str, float]:
        return {"context/total": float(server.num_contexts),
                **{f"context/{k}": v for k, v in server.upload_distance_stats().items()}}

    # Evaluation 0: the initial model, before any training
    runlog.log({**eval_rows(evaluator.evaluate(server.snapshot()), evaluator.primary, None, None, num_phases),
                "train/uploads": 0.0, "train/time": 0.0, "train/phase": 0.0, **context_row()}, step=0)

    # ── Clock ─────────────────────────────────────────────────────────────────
    total_train_time = cfg.asynchronous.total_train_time
    eval_interval = cfg.asynchronous.eval_interval
    phase_duration = total_train_time / num_phases
    start_time = time.time()
    end_time = start_time + total_train_time
    current_global_phase = 0

    # ── Ray worker pool ───────────────────────────────────────────────────────
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)

    max_workers = cfg.asynchronous.max_workers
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
            delay_cfg=to_plain_dict(cfg.client.delay),
            compression_cfg=comp_dict,
            upload_prototype=not on_arrival,
            seed=derive_seed(cfg.seed, 1000 + worker_id),
            deterministic=cfg.deterministic,
            device_str=str(device),
        )
        for worker_id in range(max_workers)
    ]

    # ── Initial dispatch ──────────────────────────────────────────────────────
    active_tasks: Dict[Any, Tuple[Any, int]] = {}
    for worker in workers:
        if not scheduler.has_available():
            break
        vehicle = scheduler.next()
        print(f"  [Scheduler] Init Dispatch -> Assigned Vehicle {vehicle} to a generic worker.")
        params, ctx = server.dispatch(vehicle, vehicle_signatures[vehicle][0] if on_arrival else None)
        task = worker.fit.remote(vehicle, params, time.time(), current_phase=0, context=ctx)
        active_tasks[task] = (worker, vehicle)

    # ── Main async event loop ─────────────────────────────────────────────────
    eval_counter, last_eval_time = 0, start_time
    train_losses: List[float] = []   # vehicle training losses since the last evaluation
    while time.time() < end_time and active_tasks:
        ready_tasks, _ = ray.wait(list(active_tasks.keys()), num_returns=1, timeout=0.1)

        for task in ready_tasks:
            worker, dispatched_vehicle = active_tasks.pop(task)
            try:
                vehicle, fit_res, returned_phase = ray.get(task)
                staleness = time.time() - fit_res.metrics.get("start_timestamp", time.time())
                server.handle_update(vehicle, fit_res, returned_phase, staleness)
                scheduler.release(vehicle, fit_res.num_examples, fit_res.metrics.get("loss", 1.0))
                if "loss" in fit_res.metrics:
                    train_losses.append(float(fit_res.metrics["loss"]))
                print(
                    f"[Phase: {returned_phase}] [t={time.time() - start_time:.1f}s] "
                    f"Vehicle {vehicle} completed (loss: {fit_res.metrics.get('loss', 0):.4f})"
                )
            except Exception as e:
                print(f"[Error] Vehicle {dispatched_vehicle} failed: {e}")
                traceback.print_exc()
                server.abandon(dispatched_vehicle)
                scheduler.release(dispatched_vehicle)

            # Hand the freed worker the next vehicle
            if time.time() < end_time and scheduler.has_available():
                next_vehicle = scheduler.next()
                print(
                    f"  [Scheduler] Handoff: Vehicle {dispatched_vehicle} finished -> "
                    f"Dispatched Vehicle {next_vehicle} to the freed worker. "
                    f"(Unique vehicles seen: {len(scheduler.seen)}/{num_vehicles})"
                )
                elapsed = time.time() - start_time
                current_phase = min(int(elapsed / phase_duration), num_phases - 1)
                if current_phase > current_global_phase:
                    print(f"\n{'='*50}\n[Server] SHIFTING PHASE: Transitioning to Phase {current_phase} "
                          f"at t={elapsed:.1f}s\n{'='*50}\n")
                    current_global_phase = current_phase

                params, ctx = server.dispatch(
                    next_vehicle, vehicle_signatures[next_vehicle][current_phase] if on_arrival else None)
                new_task = worker.fit.remote(next_vehicle, params, time.time(), current_phase, context=ctx)
                active_tasks[new_task] = (worker, next_vehicle)

        # ── Periodic evaluation (excluded from the training clock) ─────────────
        if time.time() - last_eval_time >= eval_interval:
            eval_counter += 1
            snap = server.snapshot()
            eval_start_ts = time.time()
            results = evaluator.evaluate(snap)
            del snap
            eval_overhead = time.time() - eval_start_ts
            start_time += eval_overhead
            end_time += eval_overhead

            row = eval_rows(results, evaluator.primary, cl_trackers, current_global_phase, num_phases)
            row.update({
                "train/uploads": float(server.update_count),
                "train/time": time.time() - start_time,
                "train/phase": float(current_global_phase),
                "eval/time_s": eval_overhead,
                **context_row(),
            })
            if train_losses:
                row["train/loss"] = float(np.mean(train_losses))
            train_losses = []
            runlog.log(row, step=eval_counter)

            contexts, matrix = server.assignment_matrix()
            mode_summary = " | ".join(
                f"{m}: acc {row[f'eval/{m}/accuracy']:.4f}"
                + (f", hit rate {row['routing/hit_rate']:.2f}" if m == "routed" and "routing/hit_rate" in row else "")
                for m in evaluator.modes
            )
            print(
                f"\n[t={row['train/time']:.1f}s] Evaluation {eval_counter} (eval took {eval_overhead:.1f}s): "
                f"[{evaluator.primary}] Accuracy: {row['eval/accuracy']:.4f}, "
                f"BWT (provisional): {row[f'eval/{evaluator.primary}/bwt']:.4f} "
                + (f"| train loss {row['train/loss']:.4f} " if "train/loss" in row else "")
                + f"| Contexts: {server.num_contexts}\n  [Eval] {mode_summary}"
            )
            print(format_assignment_matrix(contexts, matrix))
            if "routed" in evaluator.modes:
                print(format_routing_summary(evaluator.last_routing, server.upload_distance_stats()))
            print(f"  [Scheduler Health] {len(scheduler.seen)} out of {num_vehicles} total vehicles have participated so far.\n")

            last_eval_time = time.time()

    # ── Teardown ──────────────────────────────────────────────────────────────
    for worker in workers:
        ray.kill(worker)
    ray.shutdown()

    # ── Final evaluation + records ────────────────────────────────────────────
    final_results = evaluator.evaluate(server.snapshot())
    final_row = eval_rows(final_results, evaluator.primary, cl_trackers, current_global_phase, num_phases)
    final_row.update({
        "train/uploads": float(server.update_count),
        "train/time": time.time() - start_time,
        **context_row(),
    })
    out = runlog.final(final_row)

    contexts, matrix = server.assignment_matrix()
    print("\n[Final] Context x phase assignments (training uploads):")
    print(format_assignment_matrix(contexts, matrix))
    if "routed" in evaluator.modes:
        print(format_routing_summary(evaluator.last_routing, server.upload_distance_stats()))
    uploads = [[c, p, d, int(n)] for c, p, d, n in server.upload_log()]
    runlog.table("context/assignments", ["context", "phase", "uploads"], assignment_rows(contexts, matrix))
    runlog.table("routing/test_vehicles", ROUTING_COLUMNS, routing_rows(evaluator.last_routing))
    if run_dir is not None:
        save_csv(Path(run_dir) / "context_phase_assignments.csv",
                 ["context"] + [f"phase_{p}" for p in range(matrix.shape[1])],
                 [[int(c)] + [int(n) for n in r] for c, r in zip(contexts, matrix)])
        save_csv(Path(run_dir) / "routing_test_vehicles.csv", ROUTING_COLUMNS, routing_rows(evaluator.last_routing))
        save_csv(Path(run_dir) / "upload_log.csv", ["context", "phase", "stat", "opened_new"], uploads)
    return out
