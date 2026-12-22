"""RSUServer: what the road-side unit does on each vehicle upload and dispatch.

    handle_update(vehicle, fit_res, phase, staleness)
        1. context identification from the upload's prototype (ContextBank.assign)
        2. split weights into base / adapter
        3. mix into the shared base
        4. mix into (or initialise) the context's adapter
    params_for_dispatch(vehicle)
        base + the adapter of the vehicle's last known context (vehicle memory; replaced by
        prototype routing for stateless vehicles in roadmap step 4)

Phase labels are passed in only for bookkeeping (evaluation / analysis), never for decisions.
"""

import json
from threading import Lock
from typing import Dict, List, Optional

import numpy as np
from flwr.common import Parameters, parameters_to_ndarrays

from core.adapter_bank import AdapterBank
from core.aggregation import make_strategy_factory
from core.context_bank import ContextBank
from utils.compression_utils import partition_model_indices
from utils.evaluation import BankSnapshot


class RSUServer:
    def __init__(self, cfg, model, num_vehicles: int, phase_total_samples: List[int], verbose: bool = True):
        self.phase_total_samples = list(phase_total_samples)
        self.verbose = verbose
        self.lock = Lock()
        self.update_count = 0

        state = model.state_dict()
        init_arrays = [val.cpu().numpy() for val in state.values()]
        base_idx, adapter_idx = partition_model_indices(model)
        self.adapters = AdapterBank(
            init_arrays=init_arrays,
            base_idx=base_idx,
            adapter_idx=adapter_idx,
            strategy_factory=make_strategy_factory(cfg.aggregation, num_vehicles),
            base_alpha=cfg.base.mixing_alpha,
            adapter_alpha=cfg.adapters.mixing_alpha,
            initial_phase_samples=self.phase_total_samples[0],
            lora_aggregation=cfg.adapters.lora.aggregation,
            keys=list(state.keys()),
        )
        self.contexts = ContextBank(
            threshold=float(cfg.context.threshold),
            ema=cfg.context.prototype.ema,
            num_phases=cfg.scenario.num_phases,
        )
        # Server-side memory of each vehicle's last context (used for dispatch).
        self.vehicle_context: Dict[int, int] = {}

    # ── per upload ─────────────────────────────────────────────────────────────

    def handle_update(self, vehicle: int, fit_res, phase: int, staleness: float) -> int:
        """Applies one vehicle upload. Returns the context it was assigned to."""
        proto_str = fit_res.metrics.get("prototype", None)
        with self.lock:
            # 1. Context identification
            if proto_str is not None:
                context, dist, is_new = self.contexts.assign(np.array(json.loads(proto_str), dtype=np.float32))
                self._log_assignment(vehicle, context, dist, is_new)
                self.vehicle_context[vehicle] = context
                self.contexts.record(context, phase, dist, is_new)
            else:
                context = self.vehicle_context.get(vehicle, self.adapters.default_context())

            # 2-4. Split, mix into base, mix into adapter
            inc_base, inc_adapter = self.adapters.split(parameters_to_ndarrays(fit_res.parameters))
            phase_samples = self.phase_total_samples[phase]
            base_shift = self.adapters.update_base(inc_base, staleness, fit_res.num_examples, phase_samples)
            adapter_shift = self.adapters.update_adapter(context, inc_adapter, staleness, fit_res.num_examples, phase_samples)

            if self.verbose:
                shift = adapter_shift if isinstance(adapter_shift, str) else f"{adapter_shift:.4f}"
                print(f"  [Weight Shift] Vehicle {vehicle} | Base: {base_shift:.4f} | LoRA {context}: {shift}")
            self.update_count += 1
        return context

    # ── per dispatch ───────────────────────────────────────────────────────────

    def params_for_dispatch(self, vehicle: int) -> Parameters:
        with self.lock:
            context = self.vehicle_context.get(vehicle, self.adapters.default_context())
            return self.adapters.compose(context)

    # ── state views ────────────────────────────────────────────────────────────

    @property
    def num_contexts(self) -> int:
        return len(self.contexts)

    def snapshot(self) -> BankSnapshot:
        """Consistent copy of the state the evaluator needs."""
        with self.lock:
            return BankSnapshot(
                base=parameters_to_ndarrays(self.adapters.base),
                adapters={c: parameters_to_ndarrays(a) for c, a in self.adapters.adapters.items()},
                prototypes={c: p.copy() for c, p in self.contexts.prototypes.items()},
                phase_to_context={p: set(s) for p, s in self.contexts.phase_to_context.items()},
                base_idx=self.adapters.base_idx,
                lora_idx=self.adapters.adapter_idx,
                total_len=self.adapters.total_len,
            )

    def assignment_matrix(self):
        with self.lock:
            return self.contexts.assignment_matrix()

    def upload_distance_stats(self):
        with self.lock:
            return self.contexts.upload_distance_stats()

    def upload_log(self):
        with self.lock:
            return list(self.contexts.upload_log)

    def _log_assignment(self, vehicle: int, context: int, dist: Optional[float], is_new: bool) -> None:
        if not self.verbose:
            return
        if dist is None:
            print(f"  [Context Bank] Vehicle {vehicle} established Initial Context {context}.")
        elif is_new:
            print(f"  [Context Bank] Vehicle {vehicle} generated NEW Context {context} (Cos Dist: {dist:.3f})")
        else:
            print(f"  [Context Bank] Vehicle {vehicle} assigned Context {context} (Dist: {dist:.3f})")
