"""
VERBATIM reference: the RSU aggregation and dispatch logic of runners/async_runner.py at
commit 45ae87c (before the core/ refactor). Used only by tests/test_core_equivalence.py to prove
the refactored core/ produces bit-identical state. Do not edit the copied code.

Wrapping: the original code lived inside run_async_simulation(); here the same lines sit inside
build_legacy(). `time` is replaced by a controllable clock so staleness can be replayed.
"""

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
from utils.config import to_plain_dict
from utils.optim import build_optimizer
from utils.seeding import derive_seed, seed_everything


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


class _ReplayClock:
    now = 0.0

    def time(self):
        return self.now


time = _ReplayClock()  # shadows the `time` module for the verbatim code below


def build_legacy(cfg, model_fn, train_loaders, device):
    num_clients = len(train_loaders)

    comp_dict = to_plain_dict(cfg.context.prototype.compression)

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
    agg_cfg = cfg.aggregation

    def create_strategy(samples: int, mixing_alpha: float) -> AsynchronousStrategy:
        return AsynchronousStrategy(
            total_samples=samples,
            staleness_alpha=agg_cfg.staleness.paflm_alpha,
            fedasync_mixing_alpha=mixing_alpha,
            fedasync_a=agg_cfg.staleness.a,
            num_clients=num_clients,
            async_aggregation_strategy=agg_cfg.strategy,
            use_staleness=agg_cfg.staleness.enabled,
            use_sample_weighing=agg_cfg.sample_weighting,
        )

    # ── Phase & timing setup ──────────────────────────────────────────────────
    total_train_time = cfg.asynchronous.total_train_time
    waiting_interval = cfg.asynchronous.eval_interval
    client_strategy  = cfg.scheduler.strategy
    temperature      = cfg.scheduler.temperature
    base_alpha       = cfg.base.mixing_alpha
    adapter_alpha    = cfg.adapters.mixing_alpha
    proto_ema        = cfg.context.prototype.ema
    print(f"[Scheduler] Client selection strategy: {client_strategy}")

    num_phases  = cfg.scenario.num_phases
    phase_duration = total_train_time / num_phases

    phase_total_samples = [
        sum(len(loaders[p].dataset) for loaders in train_loaders if loaders[p] is not None)
        for p in range(num_phases)
    ]

    # ### --- ENSEMBLE CHANGE: RESTORED DUAL-SPEED ALPHAS --- ###
    base_strategy = create_strategy(phase_total_samples[0], base_alpha)
    context_strategies: Dict[int, AsynchronousStrategy] = (
        {0: create_strategy(phase_total_samples[0], adapter_alpha)} if use_lora else {}
    )

    # ── Context bank state ────────────────────────────────────────────────────
    server_context_prototypes: Dict[int, np.ndarray] = {}
    next_context_id = 0
    context_distance_threshold = float(cfg.context.threshold)  # resolved from 'auto' in main.py
    context_assignments: Dict[int, int] = {}   

    # ### --- ENSEMBLE CHANGE: Upgrade to a SET to track all contexts seen in a phase --- ###
    phase_to_context: Dict[int, set] = {p: set() for p in range(num_phases)}

    history = AsyncHistory()
    param_lock = Lock()
    update_count = 0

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
                        updated = proto_ema * server_context_prototypes[closest_ctx] + (1.0 - proto_ema) * incoming_proto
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
                    context_strategies[assigned_context] = create_strategy(phase_total_samples[phase_idx], adapter_alpha)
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

    def initial_dispatch_params():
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
        return params

    def handoff_params(next_client):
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
        return params

    def state():
        return dict(
            base=parameters_to_ndarrays(global_base_params),
            adapters={c: parameters_to_ndarrays(a) for c, a in context_adapters.items()},
            prototypes={c: p.copy() for c, p in server_context_prototypes.items()},
            assignments=dict(context_assignments),
            phase_to_context={p: set(s) for p, s in phase_to_context.items()},
            update_count=update_count,
        )

    return aggregate_result, initial_dispatch_params, handoff_params, state
