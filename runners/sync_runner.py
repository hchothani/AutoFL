import collections
import collections.abc
collections.Sequence = collections.abc.Sequence

import time
from pathlib import Path
import json
from typing import Dict, Optional, Tuple, List, Union
import numpy as np

import flwr as fl
import torch

from clients.sync_client import SyncSimulatedClient
from core.sim_clock import build_system_model
from utils.evaluation import CLTracker
from utils.cl_metrics import AccuracyMatrix
from utils.run_log import RunLog, cl_rows, eval_rows, save_csv
from utils.config import scenario_schedule
from utils.seeding import derive_seed, seed_everything

def calculate_cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a, norm_b = np.linalg.norm(vec_a), np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0: return 1.0 
    sim = np.dot(vec_a, vec_b) / (norm_a * norm_b)
    return 1.0 - sim

class ContextAwareFedAvg(fl.server.strategy.FedAvg):
    """FedAvg that logs prototype-based context assignments. The assignments are NOT used for
    aggregation or evaluation yet (the sync counterpart of the full method is roadmap step 8)."""

    def __init__(self, *args, context_threshold: float, prototype_ema: float, log_contexts: bool = True,
                 system=None, job_fn=None, **kwargs):
        super().__init__(*args, **kwargs)
        # Simulated time (same system model as the async runner): a round lasts as long as its
        # slowest participating vehicle's job; bytes are summed over participants.
        self.system, self.job_fn = system, job_fn
        self.sim_time, self.bytes_down, self.bytes_up = 0.0, 0, 0
        self.uploads, self.empty_jobs = 0, 0   # participants with data / with none this phase
        self.log_contexts = log_contexts  # context.enabled=false: plain FedAvg, no context log
        self.last_fit_loss = None         # sample-weighted mean vehicle training loss of the last round
        self.server_context_prototypes = []
        self.context_distance_threshold = context_threshold
        self.prototype_ema = prototype_ema
        self.context_assignments = {}

    def aggregate_fit(self, server_round: int, results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]], failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes], BaseException]]) -> Tuple[Optional[fl.common.Parameters], Dict[str, fl.common.Scalar]]:
        print(f"\n--- Round {server_round} Context Analysis ---")
        # Fixed order (by vehicle id): results arrive in completion order, and both the context
        # bank and FedAvg's floating-point sum depend on order, which made same-seed runs differ.
        results = sorted(results, key=lambda r: int(r[1].metrics.get("client_id", 0)))
        if self.job_fn is not None and results:
            jobs = [self.job_fn(int(r.metrics.get("client_id", 0)), server_round) for _, r in results]
            self.sim_time += max(j.total_s for j in jobs)
            self.bytes_down += sum(j.bytes_down for j in jobs)
            self.bytes_up += sum(j.bytes_up for j in jobs)
        self.empty_jobs += sum(r.num_examples == 0 for _, r in results)
        self.uploads += sum(r.num_examples > 0 for _, r in results)
        weighted = [(r.metrics["loss"], r.num_examples) for _, r in results if "loss" in r.metrics]
        if weighted:
            self.last_fit_loss = sum(l * n for l, n in weighted) / max(sum(n for _, n in weighted), 1)
        for client_proxy, fit_res in (results if self.log_contexts else []):
            cid = fit_res.metrics.get("client_id")
            proto_str = fit_res.metrics.get("prototype", None)
            
            if proto_str is not None:
                incoming_proto = np.array(json.loads(proto_str))
                if len(self.server_context_prototypes) == 0:
                    self.server_context_prototypes.append(incoming_proto)
                    assigned_context = 0
                    print(f"  [Context Bank] Vehicle {cid} established Initial Context 0.")
                else:
                    distances = [calculate_cosine_distance(incoming_proto, p) for p in self.server_context_prototypes]
                    min_dist = min(distances)
                    closest_idx = distances.index(min_dist)

                    if min_dist < self.context_distance_threshold:
                        self.server_context_prototypes[closest_idx] = (self.prototype_ema * self.server_context_prototypes[closest_idx]) + ((1.0 - self.prototype_ema) * incoming_proto)
                        assigned_context = closest_idx
                        print(f" [Context Bank] Vehicle {cid} assigned Context {assigned_context}")
                    else:
                        self.server_context_prototypes.append(incoming_proto)
                        assigned_context = len(self.server_context_prototypes) - 1
                        print(f"  [Context Bank] Vehicle {cid} generated NEW Context {assigned_context} (Cos Dist: {min_dist:.3f})")
                
                self.context_assignments[cid] = assigned_context
        
        return super().aggregate_fit(server_round, results, failures)

def run_sync_simulation(cfg, model_fn, train_loaders, test_loaders, global_test_loaders, device, wandb_enabled, run_dir=None):
    """Pure synchronous FL execution loop using standard Flower logic."""
    num_rounds = cfg.synchronous.num_rounds
    num_clients = cfg.scenario.num_vehicles
    num_phases = cfg.scenario.num_phases
    rounds_per_phase = max(1, num_rounds // num_phases)

    # Single model: evaluated as one mode, "global" (eval/global/..., headline eval/accuracy)
    runlog = RunLog(run_dir, wandb_enabled)
    schedule = scenario_schedule(cfg)          # true context of each phase (scoring only)
    n_true = max(schedule) + 1
    tracker = {"global": CLTracker(n_true)}
    matrices = {"global": AccuracyMatrix(schedule)}
    # round after which phase p ends (the last phase ends with the last round)
    phase_end_round = {(p + 1) * rounds_per_phase: p for p in range(num_phases - 1)}
    phase_end_round[num_rounds] = num_phases - 1
    strategy_ref = {}

    print(f"\n[Sync Runner] Initializing synchronous simulation for {num_rounds} rounds...")

    start_time = time.time()

    # 1. Centralized Evaluator
    def evaluate_fn(server_round: int, parameters: fl.common.NDArrays, config: Dict) -> Optional[Tuple[float, Dict]]:
        model = model_fn().to(device)
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        model.load_state_dict(state_dict, strict=True)

        current_phase = 0 if server_round == 0 else min((server_round - 1) // rounds_per_phase, num_phases - 1)
        
        model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        total_phases_loss = 0.0
        total_correct = 0
        total_total = 0
        metrics_dict = {}
        phase_accuracies = []
        
        for phase_idx, phase_loader in enumerate(global_test_loaders):
            phase_loss, correct, total = 0.0, 0, 0
            with torch.no_grad():
                for batch in phase_loader:
                    if isinstance(batch, dict):
                        images, labels = batch.get("img", batch.get("x")).to(device), batch.get("label", batch.get("y")).to(device)
                    else:
                        images, labels = batch[0].to(device), batch[1].to(device)
                    
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    phase_loss += loss.item() * labels.size(0)
                    correct += outputs.max(1)[1].eq(labels).sum().item()
                    total += labels.size(0)
            total_total += total
            total_correct += correct
            phase_accuracy = correct / max(total, 1)
            phase_accuracies.append(phase_accuracy)
            total_phases_loss += phase_loss / max(total, 1)
            metrics_dict[f"phase_{phase_idx}_accuracy"] = phase_accuracy

        avg_loss = total_phases_loss / len(global_test_loaders)
        avg_accuracy = total_correct / max(total_total, 1)

        elapsed_time = time.time() - start_time
        print(f"[Phase: {current_phase}][Round {server_round} | {elapsed_time:.1f}] Global Eval - Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.4f}")

        results = {"global": (avg_loss, {"accuracy": avg_accuracy, **metrics_dict})}
        log_dict = eval_rows(results, "global", tracker if server_round > 0 else None,
                             schedule[current_phase] if server_round > 0 else None, n_true)
        if server_round in phase_end_round:
            log_dict.update(cl_rows(matrices, phase_end_round[server_round], results, "global"))
        strategy = strategy_ref.get("strategy")
        log_dict.update({
            "train/round": float(server_round),
            "train/wall_time": elapsed_time,
            "train/sim_time": float(strategy.sim_time) if strategy is not None else 0.0,
            "comm/bytes_down": float(strategy.bytes_down) if strategy is not None else 0.0,
            "comm/bytes_up": float(strategy.bytes_up) if strategy is not None else 0.0,
            **({"comm/mb_per_upload": (strategy.bytes_down + strategy.bytes_up) / 1e6 / strategy.uploads}
               if strategy is not None and strategy.uploads else {}),
            "train/phase": float(current_phase),
            "train/uploads": float(strategy.uploads) if strategy is not None else 0.0,
            "train/empty_jobs": float(strategy.empty_jobs) if strategy is not None else 0.0,
        })
        if server_round > 0 and strategy is not None and strategy.last_fit_loss is not None:
            log_dict["train/loss"] = float(strategy.last_fit_loss)
        runlog.log(log_dict, step=server_round)
        return avg_loss, log_dict

    # Setup Contextual Configuration
    def on_fit_config_fn(server_round: int) -> Dict[str, fl.common.Scalar]:        
        current_phase = min((server_round - 1) // rounds_per_phase, num_phases - 1)
        print(f"[Server] Round {server_round} starting. Instructing all vehicles to use Phase {current_phase}")
        return {"current_phase": current_phase, "server_round": server_round}

    # Vehicle system model (simulated time and bytes per round; no time is slept)
    system = build_system_model(cfg, model_fn, train_loaders, device, num_clients)

    def job_fn(vehicle: int, server_round: int):
        phase = min((server_round - 1) // rounds_per_phase, num_phases - 1)
        loader = train_loaders[vehicle][phase]
        return system.job(vehicle, phase, len(loader.dataset) if loader is not None else 0)

    # 2. Strategy Initialization
    # Initial global model built on the server from the run seed. Without this, Flower asks a
    # random client for its parameters, and that client's model was initialised unseeded.
    seed_everything(derive_seed(cfg.seed, 3000), cfg.deterministic)
    init_model = model_fn()
    initial_parameters = fl.common.ndarrays_to_parameters(
        [v.detach().cpu().numpy() for v in init_model.state_dict().values()]
    )
    del init_model

    strategy = ContextAwareFedAvg(
        initial_parameters=initial_parameters,
        fraction_fit=cfg.synchronous.fraction_fit,
        min_fit_clients=cfg.synchronous.min_fit or num_clients,
        min_available_clients=num_clients,
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=on_fit_config_fn,
        on_evaluate_config_fn=on_fit_config_fn,
        context_threshold=float(cfg.context.threshold) if cfg.context.enabled else float("nan"),
        prototype_ema=cfg.context.prototype.ema,
        log_contexts=cfg.context.enabled,
        system=system,
        job_fn=job_fn,
    )
    strategy_ref["strategy"] = strategy

    # 3. Client Factory
    def client_fn(cid: str) -> fl.client.Client:
        client_idx = int(cid)
        return SyncSimulatedClient(
            cid=cid,
            model_fn=model_fn,
            train_loaders=train_loaders[client_idx], # Passed as list
            test_loaders=test_loaders[client_idx],   # Passed as list
            device=device,
            cfg=cfg
        ).to_client()

    # 4. Execute Simulation
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": cfg.resources.num_cpus, "num_gpus": cfg.resources.num_gpus},
        ray_init_args={
            "ignore_reinit_error": True,
        },
    )
    
    total_elapsed = time.time() - start_time
    print(f"\n[Sync Runner] Simulation Complete in {total_elapsed:.1f}s")
    
    # 5. Final metrics: the last round's evaluation (Flower evaluates after every round)
    final_row = {k: v for k, v in runlog.rows[-1].items() if k != "step"} if runlog.rows else {}
    cols = ["mode", "after_phase"] + [f"phase_{p}" for p in range(n_true)]
    rows = [["global"] + r for r in matrices["global"].table()]
    runlog.table("cl/accuracy_matrix", cols, rows)
    if run_dir is not None:
        save_csv(Path(run_dir) / "accuracy_matrix.csv", cols, rows)
    return runlog.final(final_row)
