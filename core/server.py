"""RSUServer: what the road-side unit does on each vehicle arrival and upload.

context.signature = pretrained (stateless vehicles, routing on arrival)
    dispatch(vehicle, signature)
        1. context identification from the arriving vehicle's fixed-encoder signature
           (ContextBank.assign_signature): nearest context, or a new one
        2. send shared base + that context's adapter; a context that has no adapter yet (opened by
           a vehicle still in flight) is served the adapter of the nearest context that has one
    handle_update(vehicle, fit_res, phase, staleness)
        3. split weights into base / adapter
        4. mix into the shared base
        5. mix into (or initialise, for a new context) the adapter of the context chosen on arrival
    The RSU keeps no per-vehicle memory: the only per-vehicle record is the in-flight job.

context.signature = trained (legacy)
    handle_update: context identification from the upload's trained-model prototype, then 3-5.
    params_for_dispatch(vehicle): base + the adapter of the vehicle's last known context.

Phase labels are passed in only for bookkeeping (evaluation / analysis), never for decisions.

Ablations: context.enabled=false (ContextBank sends everything to context 0); adapters.enabled=false
(no base/adapter split: the whole model is the shared "base", mixed at base.mixing_alpha).
"""

import json
from threading import Lock
from typing import Dict, List, Optional, Tuple

import numpy as np
from flwr.common import Parameters, parameters_to_ndarrays

from core.adapter_bank import AdapterBank
from core.aggregation import make_strategy_factory
from core.context_bank import ContextBank
from core.signature import Signature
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
        if cfg.adapters.enabled:
            base_idx, adapter_idx = partition_model_indices(model)
        else:
            base_idx, adapter_idx = list(range(len(init_arrays))), []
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
        threshold = cfg.context.threshold
        self.contexts = ContextBank(
            threshold=None if isinstance(threshold, str) else float(threshold),
            ema=cfg.context.prototype.ema,
            num_phases=cfg.scenario.num_phases,
            rule=cfg.context.rule,
            k=cfg.context.k,
            enabled=cfg.context.enabled,
            normalize=cfg.context.prototype.normalize,
        )
        self.on_arrival = cfg.context.signature == "pretrained"
        # legacy: server-side memory of each vehicle's last context (used for dispatch)
        self.vehicle_context: Dict[int, int] = {}
        # on arrival: in-flight job -> (context, statistic, opened a new context?)
        self.in_flight: Dict[int, Optional[Tuple[int, Optional[float], bool]]] = {}
        # context without an adapter yet -> context whose adapter it is served with meanwhile
        self.warm_start: Dict[int, int] = {}

    # ── per upload ─────────────────────────────────────────────────────────────

    def handle_update(self, vehicle: int, fit_res, phase: int, staleness: float) -> int:
        """Applies one vehicle upload. Returns the context it was assigned to."""
        proto_str = fit_res.metrics.get("prototype", None)
        with self.lock:
            # 1. Context identification
            if self.on_arrival:
                if vehicle not in self.in_flight:
                    raise RuntimeError(f"Upload from vehicle {vehicle} without an arrival (dispatch) record")
                job = self.in_flight.pop(vehicle)
                if job is None:  # vehicle had no data: no update
                    self.update_count += 1
                    return -1
                context, dist, is_new = job
                self.contexts.record(context, phase, dist, is_new)
                self.warm_start.pop(context, None)
            elif proto_str is not None:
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
        """Legacy dispatch: base + the adapter of the vehicle's last known context."""
        with self.lock:
            context = self.vehicle_context.get(vehicle, self.adapters.default_context())
            return self.adapters.compose(context)

    def dispatch(self, vehicle: int, signature: Optional[Signature] = None) -> Tuple[Parameters, Optional[int]]:
        """What an arriving vehicle receives. Returns (parameters, context or None for legacy)."""
        if not self.on_arrival:
            return self.params_for_dispatch(vehicle), None
        if signature is None:
            # A vehicle without data in this phase: nothing to identify, nothing it can contribute.
            with self.lock:
                self.in_flight[vehicle] = None
                return self.adapters.compose(self.adapters.default_context()), None
        with self.lock:
            ranked = self.contexts.ranked(signature)
            context, dist, is_new = self.contexts.assign_signature(signature)
            self.in_flight[vehicle] = (context, dist, is_new)
            served = context
            if context not in self.adapters.adapters:
                served = self.warm_start.get(context)
                if served is None:
                    with_adapter = [c for c, _ in ranked if c in self.adapters.adapters]
                    served = with_adapter[0] if with_adapter else self.adapters.default_context()
                    self.warm_start[context] = served
            self._log_assignment(vehicle, context, dist, is_new)
            return self.adapters.compose(served), context

    def abandon(self, vehicle: int) -> None:
        """A dispatched vehicle never uploaded (failure): forget its in-flight job."""
        with self.lock:
            self.in_flight.pop(vehicle, None)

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
                states={c: st.copy() for c, st in self.contexts.states.items()},
                rule=self.contexts.rule,
                warm_start=dict(self.warm_start),
                phase_to_context={p: set(s) for p, s in self.contexts.phase_to_context.items()},
                assignment_counts=dict(self.contexts.assignment_counts),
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
            print(f"  [Context Bank] Vehicle {vehicle} generated NEW Context {context} ({self.contexts.rule}: {dist:.3f})")
        else:
            print(f"  [Context Bank] Vehicle {vehicle} assigned Context {context} ({self.contexts.rule}: {dist:.3f})")
