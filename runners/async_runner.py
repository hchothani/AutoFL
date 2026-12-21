"""
async_runner.py  —  Asynchronous Federated Learning with Context-Aware LoRA Adapter Bank
=========================================================================================

CHANGE LOG: Merged Structural Hygiene with Ensemble Continual Learning Math
─────────────────────────────────────────────────────────────────────────────────────────
[RESTORED] Dual-Speed Alphas: Base strategy updates slowly (0.1) to preserve FWT/BWT, 
           while Context Adapters update rapidly (0.9).
[RESTORED] Expert Initialization: New contexts use the raw incoming client LoRA weights 
           as their pure foundation, rather than averaging them with initialized zeroes.
[UPGRADE]  Ensemble Inference: `phase_to_context` now tracks a SET of all contexts seen 
           in a phase. The evaluator fuses all active adapters for a phase and averages 
           their logits to accurately test spatio-temporally mixed datasets.
─────────────────────────────────────────────────────────────────────────────────────────
"""

import collections
import collections.abc
collections.Sequence = collections.abc.Sequence  # Compatibility shim for older Flower versions

import time
import json
import random
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader
from threading import Lock
import ray
from omegaconf import DictConfig, OmegaConf
import wandb

from flwr.common import (
    Code,
    FitRes,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from algorithms.async_fl import AsynchronousStrategy, AsyncHistory
from utils.compression_utils import find_classifier_module, partition_model_indices
from utils.prototypes import client_transform, cosine_distance as calculate_cosine_distance
from utils.evaluation import BankSnapshot, CLTracker, Evaluator


# ──────────────────────────────────────────────────────────────────────────────
# Utility helpers  
# ──────────────────────────────────────────────────────────────────────────────

def split_arrays(
    flat_arrays: List[np.ndarray],
    base_idx: List[int],
    lora_idx: List[int],
) -> tuple:
    """Slice a flat weight list into (base_weights, lora_weights)."""
    return [flat_arrays[i] for i in base_idx], [flat_arrays[i] for i in lora_idx]

def combine_arrays(
    base_arrays: List[np.ndarray],
    lora_arrays: List[np.ndarray],
    base_idx: List[int],
    lora_idx: List[int],
    total_len: int,
) -> List[np.ndarray]:
    """Zip base and LoRA weights back into a single flat list for the client."""
    combined: List[Optional[np.ndarray]] = [None] * total_len
    for i, val in zip(base_idx, base_arrays):
        combined[i] = val
    for i, val in zip(lora_idx, lora_arrays):
        combined[i] = val
    return combined  # type: ignore[return-value]

def calculate_weight_shift(
    old_params_list: List[np.ndarray],
    new_params_list: List[np.ndarray],
) -> float:
    """L1 norm of the element-wise difference between two weight snapshots."""
    return float(
        sum(np.sum(np.abs(old - new)) for old, new in zip(old_params_list, new_params_list))
    )

# ──────────────────────────────────────────────────────────────────────────────
# Persistent Ray Worker Actor (Zero-Deserialization-Leak Execution Engine)
# ──────────────────────────────────────────────────────────────────────────────

@ray.remote
class AsyncWorkerActor:
    """
    A persistent Ray worker actor that maintains its own GPU model instance.
    Trains assigned clients on demand without deserializing models or clients across Ray IPC.
    """

    def __init__(
        self,
        model_fn: Any,
        train_loaders_ref: Any,
        local_epochs: int = 3,
        learning_rate: float = 0.01,
        simulate_delay: bool = False,
        min_delay: float = 0.5,
        max_delay: float = 3.0,
        compression_cfg: Optional[Dict[str, Any]] = None,
        device_str: str = "cuda:0",
    ):
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.model = model_fn().to(self.device)
        self.train_loaders = (
            ray.get(train_loaders_ref)
            if isinstance(train_loaders_ref, ray.ObjectRef)
            else train_loaders_ref
        )
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.simulate_delay = simulate_delay
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.compression_cfg = compression_cfg or {}

    def fit(
        self,
        client_idx: int,
        params: Any,
        start_timestamp: float,
        current_phase: int,
    ) -> Tuple[int, FitRes, int]:
        start_time = time.time()
        active_train_loader = self.train_loaders[client_idx][current_phase]
        num_examples = len(active_train_loader.dataset)

        if self.simulate_delay:
            download_delay = random.uniform(self.min_delay / 2, self.max_delay / 2)
            time.sleep(download_delay)

        # Load incoming weights into the resident model
        params_nd = parameters_to_ndarrays(params)
        state_dict = self.model.state_dict()
        for key, p in zip(state_dict.keys(), params_nd):
            state_dict[key] = torch.tensor(p)
        self.model.load_state_dict(state_dict)

        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        criterion = torch.nn.CrossEntropyLoss()

        total_loss = 0.0
        num_batches = 0
        for epoch in range(self.local_epochs):
            for batch in active_train_loader:
                if isinstance(batch, dict):
                    images = batch.get("img", batch.get("x")).to(self.device)
                    labels = batch.get("label", batch.get("y")).to(self.device)
                elif isinstance(batch, (tuple, list)):
                    images, labels = batch[0].to(self.device), batch[1].to(self.device)
                else:
                    continue

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)

        # Free local optimizer and gradients to prevent VRAM accumulation
        self.model.zero_grad(set_to_none=True)
        del optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Prototype Extraction (Post-Training)
        self.model.eval()
        feature_sum = None
        feature_count = 0

        def feature_hook(module, inp, out):
            nonlocal feature_sum, feature_count
            batch_feats = inp[0].detach().cpu().numpy()
            if batch_feats.ndim > 2:
                batch_feats = batch_feats.reshape(batch_feats.shape[0], -1)

            if feature_sum is None:
                feature_sum = np.sum(batch_feats, axis=0)
            else:
                feature_sum += np.sum(batch_feats, axis=0)
            feature_count += batch_feats.shape[0]

        classifier_layer = find_classifier_module(self.model)
        hook_handle = classifier_layer.register_forward_hook(feature_hook)

        try:
            with torch.no_grad():
                for batch in active_train_loader:
                    if isinstance(batch, dict):
                        images = batch.get("img", batch.get("x")).to(self.device)
                    elif isinstance(batch, (tuple, list)):
                        images = batch[0].to(self.device)
                    else:
                        continue
                    _ = self.model(images)
        finally:
            hook_handle.remove()

        if feature_count > 0:
            raw_proto = feature_sum / feature_count
            client_prototype = client_transform(raw_proto, self.compression_cfg).tolist()
        else:
            client_prototype = None

        if self.simulate_delay:
            upload_delay = random.uniform(self.min_delay / 2, self.max_delay / 2)
            time.sleep(upload_delay)

        new_params = [val.cpu().numpy() for _, val in self.model.state_dict().items()]
        self.model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        elapsed = time.time() - start_time
        metrics = {
            "loss": avg_loss,
            "training_time": elapsed,
            "start_timestamp": start_timestamp,
            "client_id": str(client_idx),
        }
        if client_prototype is not None:
            metrics["prototype"] = json.dumps(client_prototype)

        fit_res = FitRes(
            status=Status(code=Code.OK, message="Success"),
            parameters=ndarrays_to_parameters(new_params),
            num_examples=num_examples,
            metrics=metrics,
        )
        return client_idx, fit_res, current_phase

# ──────────────────────────────────────────────────────────────────────────────
# Config helper
# ──────────────────────────────────────────────────────────────────────────────

def get_async_config(cfg: DictConfig) -> Dict[str, Any]:
    async_cfg = cfg.get("async", {})
    if isinstance(async_cfg, DictConfig):
        async_cfg = OmegaConf.to_container(async_cfg, resolve=True)
    return {
        "total_train_time":           async_cfg.get("total_train_time",       900),
        "waiting_interval":           async_cfg.get("waiting_interval",        10),
        "max_workers":                async_cfg.get("max_workers",              5),
        "aggregation_strategy":       async_cfg.get("aggregation_strategy", "fedasync"),
        "staleness_alpha":            async_cfg.get("staleness_alpha",        0.5),
        "fedasync_mixing_alpha":      async_cfg.get("fedasync_mixing_alpha",  0.9),
        "fedasync_a":                 async_cfg.get("fedasync_a",             0.5),
        "use_staleness":              async_cfg.get("use_staleness",          True),
        "use_sample_weighing":        async_cfg.get("use_sample_weighing",    True),
        "send_gradients":             async_cfg.get("send_gradients",         False),
        "server_artificial_delay":    async_cfg.get("server_artificial_delay",False),
        "is_streaming":               async_cfg.get("is_streaming",           False),
        "client_local_delay":         async_cfg.get("client_local_delay",     False),
        "simulate_delay":             async_cfg.get("simulate_delay",         True),
        "min_delay":                  async_cfg.get("min_delay",              0.5),
        "max_delay":              async_cfg.get("max_delay",              3.0),
        "client_selection_strategy":  async_cfg.get("client_selection_strategy", "round_robin"),
        "loss_temperature":           async_cfg.get("loss_temperature",       1.0),
    }

# ──────────────────────────────────────────────────────────────────────────────
# Client Scheduler
# ──────────────────────────────────────────────────────────────────────────────

def get_next_client(strategy: str, registry: dict, available_clients: list, temperature: float = 1.0) -> int:
    """Selects the next client from the available pool based on the defined strategy."""
    if not available_clients:
        raise ValueError("No clients available to schedule.")

    if strategy == "round_robin":
        return available_clients.pop(0)
    
    elif strategy == "data_weighted":
        weights = [registry[c]["data"] for c in available_clients]
        selected = random.choices(available_clients, weights=weights, k=1)[0]
        available_clients.remove(selected)
        return selected
        
    elif strategy == "loss_weighted":
        losses = [registry[c]["loss"] for c in available_clients]
        max_loss = max(losses) if losses else 0
        exp_weights = [math.exp((l - max_loss) / temperature) for l in losses]
        selected = random.choices(available_clients, weights=exp_weights, k=1)[0]
        available_clients.remove(selected)
        return selected
        
    return available_clients.pop(0)

# ──────────────────────────────────────────────────────────────────────────────
# Main simulation entrypoint
# ──────────────────────────────────────────────────────────────────────────────

def run_async_simulation(
    cfg,
    async_cfg,
    model_fn,
    train_loaders,
    test_loaders,
    global_test_loaders,
    device,
    wandb_enabled,
):
    num_clients = len(train_loaders)

    raw_comp = cfg.get("context", {}).get("compression", {})
    comp_dict = OmegaConf.to_container(raw_comp, resolve=True) if OmegaConf.is_config(raw_comp) else dict(raw_comp) if raw_comp else {}

    # ── Model & weight-index initialisation ───────────────────────────────────
    global_model = model_fn().to(device)
    global_keys = list(global_model.state_dict().keys())
    global_params = [val.cpu().numpy() for _, val in global_model.state_dict().items()]

    base_indices, lora_indices = partition_model_indices(global_model)
    use_lora = len(lora_indices) > 0
    total_param_len = len(global_keys)

    global_arrays = [val.cpu().numpy() for _, val in global_model.state_dict().items()]
    init_base, init_lora = split_arrays(global_arrays, base_indices, lora_indices)

    # Shared backbone (updated on every client result regardless of context)
    global_base_params = ndarrays_to_parameters(init_base)

    # Context adapter bank:  context_id (int) → Flower Parameters (LoRA weights only)
    context_adapters: Dict[int, Any] = (
        {0: ndarrays_to_parameters(init_lora)} if use_lora else {}
    )

    # ── Strategy factory ──────────────────────────────────────────────────────
    def create_strategy(samples: int, custom_alpha: Optional[float] = None) -> AsynchronousStrategy:
        alpha = custom_alpha if custom_alpha is not None else async_cfg["fedasync_mixing_alpha"]
        return AsynchronousStrategy(
            total_samples=samples,
            staleness_alpha=async_cfg["staleness_alpha"],
            fedasync_mixing_alpha=alpha,
            fedasync_a=async_cfg["fedasync_a"],
            num_clients=num_clients,
            async_aggregation_strategy=async_cfg["aggregation_strategy"],
            use_staleness=async_cfg["use_staleness"],
            use_sample_weighing=async_cfg["use_sample_weighing"],
        )

    # ── Phase & timing setup ──────────────────────────────────────────────────
    total_train_time = async_cfg["total_train_time"]
    waiting_interval = async_cfg["waiting_interval"]
    client_strategy  = async_cfg["client_selection_strategy"]
    temperature      = async_cfg["loss_temperature"]
    print(f"[Scheduler] Client selection strategy: {client_strategy}")

    cl_enabled  = cfg.get("cl", {}).get("enabled", False)
    num_phases  = cfg.get("cl", {}).get("num_experiences", 1) if cl_enabled else 1
    phase_duration = total_train_time / num_phases

    phase_total_samples = [
        sum(len(loaders[p].dataset) for loaders in train_loaders if loaders[p] is not None)
        for p in range(num_phases)
    ]

    # ### --- ENSEMBLE CHANGE: RESTORED DUAL-SPEED ALPHAS --- ###
    base_strategy = create_strategy(phase_total_samples[0], custom_alpha=0.1)
    context_strategies: Dict[int, AsynchronousStrategy] = (
        {0: create_strategy(phase_total_samples[0], custom_alpha=0.9)} if use_lora else {}
    )

    # ── Context bank state ────────────────────────────────────────────────────
    server_context_prototypes: Dict[int, np.ndarray] = {}
    next_context_id = 0
    raw_threshold = cfg.get("context", {}).get("threshold", 0.15)
    try:
        context_distance_threshold = float(raw_threshold)
    except (ValueError, TypeError):
        context_distance_threshold = 0.35
    context_assignments: Dict[int, int] = {}   

    # ### --- ENSEMBLE CHANGE: Upgrade to a SET to track all contexts seen in a phase --- ###
    phase_to_context: Dict[int, set] = {p: set() for p in range(num_phases)}

    history = AsyncHistory()
    param_lock = Lock()

    current_global_phase = 0

    # ── Evaluator (oracle and/or prototype routing, see utils/evaluation.py) ──
    raw_eval = cfg.get("eval", {})
    eval_dict = OmegaConf.to_container(raw_eval, resolve=True) if OmegaConf.is_config(raw_eval) else dict(raw_eval or {})
    evaluator = Evaluator(global_model, global_test_loaders, device, eval_dict, comp_dict)
    cl_trackers = {mode: CLTracker(num_phases) for mode in evaluator.modes}
    print(f"[Eval] Routing modes: {evaluator.modes} | primary: {evaluator.primary} "
          f"| test vehicle size: {evaluator.vehicle_size}")

    def take_snapshot() -> BankSnapshot:
        """Copy of the RSU state; call with param_lock held."""
        return BankSnapshot(
            base=parameters_to_ndarrays(global_base_params),
            adapters={c: parameters_to_ndarrays(a) for c, a in context_adapters.items()},
            prototypes={c: p.copy() for c, p in server_context_prototypes.items()},
            phase_to_context={p: set(s) for p, s in phase_to_context.items()},
            base_idx=base_indices,
            lora_idx=lora_indices,
            total_len=total_param_len,
        )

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

    # ── Initial evaluation ────────────────────────────────────────────────────
    with param_lock:
        initial_snap = take_snapshot()
    _, _, initial_log = flatten_results(evaluator.evaluate(initial_snap), phase_for_cl=None)
    del initial_snap

    if wandb_enabled:
        wandb.log({**initial_log, "async/updates": 0, "async/elapsed_time": 0.0}, step=0)

    start_time   = time.time()
    end_time     = start_time + total_train_time
    update_count = 0

    # ── Inner aggregation callback ─────────────────────────────────────────────
    def aggregate_result(client_idx: int, fit_res, phase_idx: int) -> float:
        nonlocal global_base_params, update_count, server_context_prototypes, next_context_id
        t_diff   = time.time() - fit_res.metrics.get("start_timestamp", time.time())
        proto_str = fit_res.metrics.get("prototype", None)

        with param_lock:
            # ── 1. CONTEXT ROUTING (100% Phase-Agnostic) ──────────────────────
            if proto_str is not None:
                incoming_proto = np.array(json.loads(proto_str), dtype=np.float32)
                p_norm = np.linalg.norm(incoming_proto)
                if p_norm > 1e-8:
                    incoming_proto = incoming_proto / p_norm

                if len(server_context_prototypes) == 0:
                    assigned_context = next_context_id
                    server_context_prototypes[assigned_context] = incoming_proto
                    next_context_id += 1
                    print(f"  [Context Bank] Vehicle {client_idx} established Initial Context {assigned_context}.")
                else:
                    active_ctx_keys = list(server_context_prototypes.keys())
                    distances = [
                        calculate_cosine_distance(incoming_proto, server_context_prototypes[k])
                        for k in active_ctx_keys
                    ]
                    min_dist = min(distances)
                    closest_ctx = active_ctx_keys[distances.index(min_dist)]

                    if min_dist < context_distance_threshold:
                        # Radial unit-norm EMA update
                        updated = 0.9 * server_context_prototypes[closest_ctx] + 0.1 * incoming_proto
                        up_norm = np.linalg.norm(updated)
                        server_context_prototypes[closest_ctx] = updated / up_norm if up_norm > 1e-8 else updated
                        assigned_context = closest_ctx
                        print(f"  [Context Bank] Vehicle {client_idx} assigned Context {assigned_context} (Dist: {min_dist:.3f})")
                    else:
                        assigned_context = next_context_id
                        server_context_prototypes[assigned_context] = incoming_proto
                        next_context_id += 1
                        print(f"  [Context Bank] Vehicle {client_idx} generated NEW Context {assigned_context} (Cos Dist: {min_dist:.3f})")

                context_assignments[client_idx] = assigned_context
                phase_to_context[phase_idx].add(assigned_context)
            else:
                default_ctx = max(context_adapters.keys()) if context_adapters else 0
                assigned_context = context_assignments.get(client_idx, default_ctx)

            # ── 2. UNPACK INCOMING WEIGHTS ───────────────────────────────────
            incoming_arrays = parameters_to_ndarrays(fit_res.parameters)
            inc_base, inc_lora = split_arrays(incoming_arrays, base_indices, lora_indices)

            # ── 3. UPDATE GLOBAL BASE (universal shared knowledge) ───────────
            old_base = parameters_to_ndarrays(global_base_params)
            base_strategy.total_samples = phase_total_samples[phase_idx]
            global_base_params = base_strategy.average(
                global_base_params,
                ndarrays_to_parameters(inc_base),
                t_diff,
                fit_res.num_examples,
            )
            new_base   = parameters_to_ndarrays(global_base_params)
            base_shift = calculate_weight_shift(old_base, new_base)

            # ── 4. UPDATE CONTEXT ADAPTER (domain specialisation) ────────────
            lora_shift: Any = 0.0
            if use_lora:
                if assigned_context not in context_adapters:
                    context_adapters[assigned_context] = ndarrays_to_parameters(inc_lora)
                    context_strategies[assigned_context] = create_strategy(phase_total_samples[phase_idx], custom_alpha=0.9)
                    lora_shift = "INITIALIZED"
                else:
                    old_lora = parameters_to_ndarrays(context_adapters[assigned_context])
                    context_strategies[assigned_context].total_samples = phase_total_samples[phase_idx]
                    context_adapters[assigned_context] = context_strategies[assigned_context].average(
                        context_adapters[assigned_context],
                        ndarrays_to_parameters(inc_lora),
                        t_diff,
                        fit_res.num_examples,
                    )
                    new_lora = parameters_to_ndarrays(context_adapters[assigned_context])
                    lora_shift = f"{calculate_weight_shift(old_lora, new_lora):.4f}"

            print(
                f"  [Weight Shift] Vehicle {client_idx} | "
                f"Base: {base_shift:.4f} | LoRA {assigned_context}: {lora_shift}"
            )

        update_count += 1
        return t_diff

    # ── Ray Cluster & Worker Pool Setup ─────────────────────────────────────────
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False)

    max_workers = async_cfg.get("max_workers")
    if not max_workers:
        total_cpus = ray.cluster_resources().get("CPU", 1.0)
        cpus_per_client = cfg.client.num_cpus or 1.0
        max_workers = max(1, int(total_cpus // cpus_per_client))
        print(f"[Ray] Auto-detected hardware concurrency limit: {max_workers} active tasks")

    print(f"\nDeploying pool of {max_workers} persistent Worker Actors to the Ray cluster...")
    train_loaders_ref = ray.put(train_loaders)
    workers = [
        AsyncWorkerActor.options(
            num_cpus=cfg.client.num_cpus,
            num_gpus=cfg.client.num_gpus,
        ).remote(
            model_fn=model_fn,
            train_loaders_ref=train_loaders_ref,
            local_epochs=cfg.client.local_epochs,
            learning_rate=cfg.client.learning_rate,
            simulate_delay=async_cfg["simulate_delay"],
            min_delay=async_cfg["min_delay"],
            max_delay=async_cfg["max_delay"],
            compression_cfg=comp_dict,
            device_str=str(device),
        )
        for _ in range(max_workers)
    ]

    # ── Initial Dispatch ────────────────────────────────────────────────────────
    client_registry = {i: {"data": 1.0, "loss": 1.0} for i in range(num_clients)}
    available_clients = list(range(num_clients))
    unique_vehicles_trained = set()

    # Track the active tasks mapped to a Tuple of (WorkerActor, Client_Idx)
    active_tasks: Dict[Any, Tuple[Any, int]] = {}
    eval_counter, last_eval_time = 0, start_time

    for worker in workers:
        if not available_clients:
            break
        client_idx = get_next_client(client_strategy, client_registry, available_clients, temperature)
        unique_vehicles_trained.add(client_idx)
        print(f"  [Scheduler] Init Dispatch -> Assigned Vehicle {client_idx} to a generic worker.")

        with param_lock:
            if use_lora:
                default_ctx = max(context_adapters.keys()) if context_adapters else 0
                combined = combine_arrays(
                    parameters_to_ndarrays(global_base_params),
                    parameters_to_ndarrays(context_adapters[default_ctx]),
                    base_indices, lora_indices, total_param_len,
                )
                params = ndarrays_to_parameters(combined)
            else:
                params = global_base_params

        # Send the client index and parameters to the resident worker
        task = worker.fit.remote(client_idx, params, time.time(), current_phase=0)
        active_tasks[task] = (worker, client_idx)

    # ── Main async event loop ──────────────────────────────────────────────────
    while time.time() < end_time and active_tasks:
        ready_tasks, _ = ray.wait(list(active_tasks.keys()), num_returns=1, timeout=0.1)

        for task in ready_tasks:
            # Pop the task to retrieve both the generic worker and the completed client ID
            worker, returned_client_idx = active_tasks.pop(task)

            try:
                client_idx_from_tuple, fit_res, returned_phase = ray.get(task)
                t_diff = aggregate_result(client_idx_from_tuple, fit_res, returned_phase)

                client_registry[client_idx_from_tuple]["data"] = fit_res.num_examples
                client_registry[client_idx_from_tuple]["loss"] = fit_res.metrics.get("loss", 1.0)
                available_clients.append(client_idx_from_tuple)

                print(
                    f"[Phase: {returned_phase}] [t={time.time() - start_time:.1f}s] "
                    f"Vehicle {client_idx_from_tuple} completed (loss: {fit_res.metrics.get('loss', 0):.4f})"
                )
            except Exception as e:
                print(f"[Error] Vehicle {returned_client_idx} failed: {e}")
                import traceback
                traceback.print_exc()
                available_clients.append(returned_client_idx)

            # Dispatch a new task specifically to the worker that just finished
            if time.time() < end_time and available_clients:
                next_client = get_next_client(client_strategy, client_registry, available_clients, temperature)
                unique_vehicles_trained.add(next_client)

                print(
                    f"  [Scheduler] Handoff: Vehicle {returned_client_idx} finished -> "
                    f"Dispatched Vehicle {next_client} to the freed worker. "
                    f"(Unique vehicles seen: {len(unique_vehicles_trained)}/{num_clients})"
                )

                elapsed = time.time() - start_time
                current_phase = min(int(elapsed / phase_duration), num_phases - 1)

                if current_phase > current_global_phase:
                    print(f"\n{'='*50}")
                    print(f"[Server] SHIFTING PHASE: Transitioning to Phase {current_phase} at t={elapsed:.1f}s")
                    print(f"{'='*50}\n")
                    current_global_phase = current_phase

                with param_lock:
                    default_ctx = max(context_adapters.keys()) if context_adapters else 0
                    assigned_context = context_assignments.get(next_client, default_ctx)
                    if use_lora:
                        assigned_adapter = context_adapters.get(assigned_context, context_adapters[default_ctx])
                        combined = combine_arrays(
                            parameters_to_ndarrays(global_base_params),
                            parameters_to_ndarrays(assigned_adapter),
                            base_indices, lora_indices, total_param_len,
                        )
                        params = ndarrays_to_parameters(combined)
                    else:
                        params = global_base_params

                new_task = worker.fit.remote(next_client, params, time.time(), current_phase)
                active_tasks[new_task] = (worker, next_client)

        # ── Periodic evaluation ────────────────────────────────────────────────
        if time.time() - last_eval_time >= waiting_interval:
            eval_counter += 1
            
            with param_lock:
                snap = take_snapshot()

            eval_start_ts = time.time()
            results = evaluator.evaluate(snap)
            del snap
            eval_overhead = time.time() - eval_start_ts
            start_time += eval_overhead
            end_time += eval_overhead

            loss, acc, log_dict = flatten_results(results, phase_for_cl=current_global_phase)
            mode_summary = " | ".join(
                f"{m}: acc {log_dict[f'async/{m}/accuracy']:.4f}"
                + (f", routing {log_dict[f'async/{m}/routing_acc']:.2f}" if f"async/{m}/routing_acc" in log_dict else "")
                for m in evaluator.modes
            )
            print(
                f"\n[t={time.time() - start_time:.1f}s] Evaluation {eval_counter} (eval took {eval_overhead:.1f}s): "
                f"[{evaluator.primary}] Loss: {loss:.4f}, Accuracy: {acc:.4f}, "
                f"BWT: {log_dict['async/bwt']:.4f}, FWT: {log_dict['async/fwt']:.4f} "
                f"| Active Contexts: {len(server_context_prototypes)}\n  [Eval] {mode_summary}"
            )
            print(f"  [Scheduler Health] {len(unique_vehicles_trained)} out of {num_clients} total vehicles have participated so far.\n")

            if wandb_enabled:
                log_dict.update({
                    "async/updates":        update_count,
                    "async/elapsed_time":   time.time() - start_time,
                    "async/total_contexts": len(server_context_prototypes),
                })
                wandb.log(log_dict, step=eval_counter)

            last_eval_time = time.time()

    # ── Teardown ───────────────────────────────────────────────────────────────
    for worker in workers:
        ray.kill(worker)
    ray.shutdown()

    # ── Final evaluation ───────────────────────────────────────────────────────
    with param_lock:
        final_snap = take_snapshot()
    final_results = evaluator.evaluate(final_snap)
    final_loss, final_metrics = final_results[evaluator.primary]

    out = {
        "final_loss":     final_loss,
        "final_accuracy": final_metrics.get("accuracy"),
        "total_updates":  update_count,
        "elapsed_time":   time.time() - start_time,
        "total_contexts": len(server_context_prototypes),
        "eval_primary":   evaluator.primary,
    }
    for mode, (m_loss, m_metrics) in final_results.items():
        out[f"final_{mode}_accuracy"] = m_metrics.get("accuracy")
        if "routing_acc" in m_metrics:
            out[f"final_{mode}_routing_acc"] = m_metrics["routing_acc"]
    return out
