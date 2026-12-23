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

import csv
import json
import random
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import ray
import torch
import wandb
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from core.scheduler import VehicleScheduler
from core.server import RSUServer
from core.training import compute_prototype, load_arrays, local_train, model_arrays, recalibrate_bn
from utils.config import to_plain_dict
from utils.evaluation import CLTracker, Evaluator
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


def assignment_table(contexts: List[int], matrix: np.ndarray):
    return wandb.Table(
        columns=["context", "phase", "uploads"],
        data=[[int(c), int(p), int(matrix[i, p])] for i, c in enumerate(contexts) for p in range(matrix.shape[1])],
    )


def format_routing_summary(records: List[Dict[str, Any]], train_stats: Dict[str, float]) -> str:
    """Test-vehicle routing (true phase x routed context) and distance diagnostics."""
    if not records:
        return "  [Routing] (no prototype-routed evaluation)"
    phases = sorted({r["phase"] for r in records})
    contexts = sorted({r["routed"] for r in records if r["routed"] is not None})
    lines = ["  [Routing] phase \\ routed ctx " + " ".join(f"{c:>5}" for c in contexts)]
    for p in phases:
        row = [sum(1 for r in records if r["phase"] == p and r["routed"] == c) for c in contexts]
        lines.append(f"  [Routing] {p:>19} " + " ".join(f"{n:>5}" for n in row))
    test_routed = np.mean([r["dist_routed"] for r in records])
    test_correct = [r["dist_correct"] for r in records if r["hit"] >= 0 and not np.isnan(r["dist_correct"])]
    parts = [f"test vehicles: dist to routed ctx {test_routed:.3f}"]
    if test_correct:
        parts.append(f", to a correct ctx {np.mean(test_correct):.3f}")
    if "merge_dist_mean" in train_stats:
        parts.append(f"| train uploads merged at {train_stats['merge_dist_mean']:.3f}")
    if "open_dist_mean" in train_stats:
        parts.append(f"opened new ctx at {train_stats['open_dist_mean']:.3f}")
    lines.append("  [Routing] " + " ".join(parts))
    return "\n".join(lines)


def save_records_csv(path: Path, records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    keys = list(dict.fromkeys(k for r in records for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def save_assignment_csv(path: Path, contexts: List[int], matrix: np.ndarray) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["context"] + [f"phase_{p}" for p in range(matrix.shape[1])])
        for c, row in zip(contexts, matrix):
            writer.writerow([c] + [int(n) for n in row])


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

    def flatten_results(results, phase_for_cl: Optional[int]) -> Tuple[float, float, Dict[str, float]]:
        """Adds CL metrics per mode and flattens to W&B keys.

        The primary mode is logged under the legacy keys (async/accuracy, async/phase_i_accuracy, ...)
        so existing dashboards keep working; every mode is also logged under async/<mode>/...
        """
        out: Dict[str, float] = {}
        for mode, (m_loss, m_metrics) in results.items():
            m_metrics = dict(m_metrics)
            phase_accs = [m_metrics[f"phase_{i}_accuracy"] for i in range(num_phases)]
            if phase_for_cl is None:
                cl_trackers[mode].set_initial(phase_accs)
            else:
                m_metrics.update(cl_trackers[mode].update(phase_for_cl, phase_accs))
            out[f"async/{mode}/loss"] = m_loss
            for k, v in m_metrics.items():
                out[f"async/{mode}/{k}"] = v
            if mode == evaluator.primary:
                out["async/loss"] = m_loss
                for k, v in m_metrics.items():
                    out[f"async/{k}"] = v
        return out["async/loss"], out["async/accuracy"], out

    _, _, initial_log = flatten_results(evaluator.evaluate(server.snapshot()), phase_for_cl=None)
    if wandb_enabled:
        wandb.log({**initial_log, "async/updates": 0, "async/elapsed_time": 0.0}, step=0)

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
    while time.time() < end_time and active_tasks:
        ready_tasks, _ = ray.wait(list(active_tasks.keys()), num_returns=1, timeout=0.1)

        for task in ready_tasks:
            worker, dispatched_vehicle = active_tasks.pop(task)
            try:
                vehicle, fit_res, returned_phase = ray.get(task)
                staleness = time.time() - fit_res.metrics.get("start_timestamp", time.time())
                server.handle_update(vehicle, fit_res, returned_phase, staleness)
                scheduler.release(vehicle, fit_res.num_examples, fit_res.metrics.get("loss", 1.0))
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

            loss, acc, log_dict = flatten_results(results, phase_for_cl=current_global_phase)
            contexts, matrix = server.assignment_matrix()
            mode_summary = " | ".join(
                f"{m}: acc {log_dict[f'async/{m}/accuracy']:.4f}"
                + (f", routing {log_dict[f'async/{m}/routing_acc']:.2f}" if f"async/{m}/routing_acc" in log_dict else "")
                for m in evaluator.modes
            )
            print(
                f"\n[t={time.time() - start_time:.1f}s] Evaluation {eval_counter} (eval took {eval_overhead:.1f}s): "
                f"[{evaluator.primary}] Loss: {loss:.4f}, Accuracy: {acc:.4f}, "
                f"BWT: {log_dict['async/bwt']:.4f}, FWT: {log_dict['async/fwt']:.4f} "
                f"| Active Contexts: {server.num_contexts}\n  [Eval] {mode_summary}"
            )
            train_stats = server.upload_distance_stats()
            print(format_assignment_matrix(contexts, matrix))
            if "prototype" in evaluator.modes:
                print(format_routing_summary(evaluator.last_routing, train_stats))
            print(f"  [Scheduler Health] {len(scheduler.seen)} out of {num_vehicles} total vehicles have participated so far.\n")

            if wandb_enabled:
                log_dict.update({
                    "async/updates": server.update_count,
                    "async/elapsed_time": time.time() - start_time,
                    "async/total_contexts": server.num_contexts,
                    "async/context_phase_assignments": assignment_table(contexts, matrix),
                    **{f"async/train/{k}": v for k, v in train_stats.items()},
                })
                wandb.log(log_dict, step=eval_counter)

            last_eval_time = time.time()

    # ── Teardown ──────────────────────────────────────────────────────────────
    for worker in workers:
        ray.kill(worker)
    ray.shutdown()

    # ── Final evaluation + records ────────────────────────────────────────────
    final_results = evaluator.evaluate(server.snapshot())
    final_loss, final_metrics = final_results[evaluator.primary]

    contexts, matrix = server.assignment_matrix()
    print("\n[Final] Context x phase assignments (training uploads):")
    print(format_assignment_matrix(contexts, matrix))
    if "prototype" in evaluator.modes:
        print(format_routing_summary(evaluator.last_routing, server.upload_distance_stats()))
    if run_dir is not None:
        save_assignment_csv(Path(run_dir) / "context_phase_assignments.csv", contexts, matrix)
        save_records_csv(Path(run_dir) / "routing_test_vehicles.csv", evaluator.last_routing)
        save_records_csv(Path(run_dir) / "upload_log.csv", [
            {"context": c, "phase": p, "distance": d, "opened_new": int(n)} for c, p, d, n in server.upload_log()
        ])
    if wandb_enabled:
        wandb.log({"async/final_context_phase_assignments": assignment_table(contexts, matrix)})

    out = {
        "final_loss": final_loss,
        "final_accuracy": final_metrics.get("accuracy"),
        "total_updates": server.update_count,
        "elapsed_time": time.time() - start_time,
        "total_contexts": server.num_contexts,
        "eval_primary": evaluator.primary,
    }
    for mode, (m_loss, m_metrics) in final_results.items():
        out[f"final_{mode}_accuracy"] = m_metrics.get("accuracy")
        if "routing_acc" in m_metrics:
            out[f"final_{mode}_routing_acc"] = m_metrics["routing_acc"]
    return out
