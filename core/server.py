"""RSUServer: what the road-side unit does on each vehicle arrival and upload.

context.signature = pretrained (stateless vehicles, routing on arrival)
    dispatch(vehicle, signature)
        1. context identification from the arriving vehicle's fixed-encoder signature
           (ContextBank.assign_signature): nearest context, or a new one
        2. send shared base + that context's adapter; a context that has no adapter yet (opened by
           a vehicle still in flight) is served the adapter of the nearest context that has one
    handle_update(vehicle, fit_res, phase, elapsed)
        3. split weights into base / adapter
        4. mix into the shared base
        5. mix into (or initialise, for a new context) the adapter of the context chosen on arrival
    The RSU keeps no per-vehicle memory: the only per-vehicle record is the in-flight job.

context.signature = trained (legacy)
    handle_update: context identification from the upload's trained-model prototype, then 3-5.
    params_for_dispatch(vehicle): base + the adapter of the vehicle's last known context.

Phase labels are passed in only for bookkeeping (evaluation / analysis), never for decisions.

Staleness (asynchronous.staleness)
    versions: base staleness = updates of the shared base since the vehicle was dispatched;
              adapter staleness = updates of the receiving context's adapter since dispatch
              (FedBuff / FedAsync definition; independent of the clock)
    seconds:  time since dispatch on the run's clock (`elapsed`), for both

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
from utils.config import num_true_contexts
from utils.evaluation import BankSnapshot


class RSUServer:
    def __init__(self, cfg, model, num_vehicles: int, phase_total_samples: List[int], verbose: bool = True,
                 phase_vehicles: Optional[List[int]] = None):
        self.phase_total_samples = list(phase_total_samples)
        # Async sample weighting: mixing *= n_vehicle / reference[phase]
        #   relative:    reference = mean data per vehicle with data in the phase (an average vehicle: 1)
        #   phase_total: reference = all of the phase's data (before the async/sync diagnostic)
        if cfg.aggregation.sample_weight_norm == "relative":
            counts = list(phase_vehicles) if phase_vehicles is not None else [num_vehicles] * len(self.phase_total_samples)
            self.sample_reference = [t / max(c, 1) for t, c in zip(self.phase_total_samples, counts)]
        else:
            self.sample_reference = list(self.phase_total_samples)
        self.verbose = verbose
        self.lock = Lock()
        self.update_count = 0                       # uploads that updated the model
        self.empty_jobs = 0                         # jobs of vehicles with no data (no update)
        self.staleness_unit = cfg.asynchronous.staleness
        self.sample_weighting = bool(cfg.aggregation.sample_weighting)   # sync rounds: FedAvg weights
        self.base_version = 0                       # updates mixed into the shared base
        self.adapter_version: Dict[int, int] = {}   # context -> updates mixed into its adapter
        self.dispatch_version: Dict[int, Tuple[int, Dict[int, int]]] = {}  # vehicle -> versions at dispatch
        self.last_upload: Dict = {}                 # what the last handle_update did (for logging)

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
            initial_phase_samples=self.sample_reference[0],
            lora_aggregation=cfg.adapters.lora.aggregation,
            keys=list(state.keys()),
        )
        threshold = cfg.context.threshold
        self.contexts = ContextBank(
            threshold=None if isinstance(threshold, str) else float(threshold),
            ema=cfg.context.prototype.ema,
            num_phases=num_true_contexts(cfg),   # bookkeeping columns = true contexts
            rule=cfg.context.rule,
            k=cfg.context.k,
            enabled=cfg.context.enabled,
            normalize=cfg.context.prototype.normalize,
            label_aware=cfg.context.label_aware.enabled,
            merge_every=cfg.context.label_aware.merge_every,
        )
        self.merges_applied = 0                    # entries of contexts.merge_log already applied
        self.on_arrival = cfg.context.signature == "pretrained"
        # legacy: server-side memory of each vehicle's last context (used for dispatch)
        self.vehicle_context: Dict[int, int] = {}
        # on arrival: in-flight job -> (context, statistic, opened a new context?)
        self.in_flight: Dict[int, Optional[Tuple[int, Optional[float], bool]]] = {}
        # context without an adapter yet -> context whose adapter it is served with meanwhile
        self.warm_start: Dict[int, int] = {}

    # ── per upload ─────────────────────────────────────────────────────────────

    def _staleness(self, vehicle: int, context: int, elapsed: Optional[float]) -> Tuple[float, float]:
        base_v, adapter_v = self.dispatch_version.pop(vehicle, (self.base_version, dict(self.adapter_version)))
        if self.staleness_unit == "seconds":
            if elapsed is None:
                raise ValueError("asynchronous.staleness=seconds needs the time since dispatch (elapsed)")
            return float(elapsed), float(elapsed)
        return (float(self.base_version - base_v),
                float(self.adapter_version.get(context, 0) - adapter_v.get(context, 0)))

    def _identify(self, vehicle: int, fit_res, label: int) -> Optional[Tuple[int, Optional[float], bool]]:
        """Context of an upload: the one chosen on arrival (signature) or, legacy, from the
        upload's prototype. None for a vehicle with no data (counted as an empty job). Call under lock."""
        dist, is_new = None, False
        if self.on_arrival:
            if vehicle not in self.in_flight:
                raise RuntimeError(f"Upload from vehicle {vehicle} without an arrival (dispatch) record")
            job = self.in_flight.pop(vehicle)
            if job is None:  # vehicle had no data: no update
                self.dispatch_version.pop(vehicle, None)
                self.empty_jobs += 1
                return None
            context, dist, is_new = job
            context = self.contexts.resolve(context)
            self.contexts.record(context, label, dist, is_new)
            self.warm_start.pop(context, None)
        elif fit_res.num_examples == 0:  # legacy path, vehicle had no data: no update
            self.dispatch_version.pop(vehicle, None)
            self.empty_jobs += 1
            return None
        elif fit_res.metrics.get("prototype") is not None:
            proto = np.array(json.loads(fit_res.metrics["prototype"]), dtype=np.float32)
            context, dist, is_new = self.contexts.assign(proto)
            self._log_assignment(vehicle, context, dist, is_new)
            self.vehicle_context[vehicle] = context
            self.contexts.record(context, label, dist, is_new)
        else:
            context = self.vehicle_context.get(vehicle, self.adapters.default_context())
        return context, dist, is_new

    def handle_update(self, vehicle: int, fit_res, phase: int, elapsed: Optional[float] = None,
                      staleness: Optional[float] = None, truth: Optional[int] = None) -> int:
        """Applies one vehicle upload (asynchronous). Returns the context it was assigned to.

        phase: the phase (position in the stream) the job trained in; sets the sample weighting.
        truth: its true context (scenario.schedule[phase]), recorded for scoring only; default phase.
        elapsed: time since dispatch on the run's clock (used when staleness is in seconds).
        staleness: explicit staleness for base and adapter (overrides asynchronous.staleness;
        used by tests and the equivalence reference)."""
        label = phase if truth is None else int(truth)
        with self.lock:
            # 1. Context identification
            ident = self._identify(vehicle, fit_res, label)
            if ident is None:
                self.last_upload = {"context": -1, "empty": True}
                return -1
            context, dist, is_new = ident

            # 2-4. Split, mix into base, mix into adapter
            if staleness is not None:
                self.dispatch_version.pop(vehicle, None)
                st_base = st_adapter = float(staleness)
            else:
                st_base, st_adapter = self._staleness(vehicle, context, elapsed)
            inc_base, inc_adapter = self.adapters.split(parameters_to_ndarrays(fit_res.parameters))
            phase_samples = self.sample_reference[phase]
            base_shift = self.adapters.update_base(inc_base, st_base, fit_res.num_examples, phase_samples)
            adapter_shift = self.adapters.update_adapter(context, inc_adapter, st_adapter, fit_res.num_examples, phase_samples)
            self.base_version += 1
            if self.adapters.has_adapters:
                self.adapter_version[context] = self.adapter_version.get(context, 0) + 1
            self.last_upload = {"context": context, "stat": dist, "opened_new": bool(is_new),
                                "staleness_base": st_base, "staleness_adapter": st_adapter}

            if self.verbose:
                shift = adapter_shift if isinstance(adapter_shift, str) else f"{adapter_shift:.4f}"
                print(f"  [Weight Shift] Vehicle {vehicle} | Base: {base_shift:.4f} | LoRA {context}: {shift}")
            self.update_count += 1
        return context

    def aggregate_round(self, uploads: List[Tuple[int, object, int, Optional[int]]]) -> List[Dict]:
        """Applies one synchronous round: uploads = [(vehicle, fit_res, phase, truth)], all
        dispatched with the same model version. FedAvg: the shared base becomes the (sample-)
        weighted mean of every participant's base; each context's adapter becomes the weighted
        mean of the adapters of the participants routed to it (a new context starts from that
        mean); contexts with no participant keep theirs. Staleness is 0 by construction.
        Returns one record per upload, in input order (as last_upload; empty jobs included)."""
        with self.lock:
            records, bases, base_w = [], [], []
            by_context: Dict[int, Tuple[List, List]] = {}
            for vehicle, fit_res, phase, truth in uploads:
                ident = self._identify(vehicle, fit_res, phase if truth is None else int(truth))
                if ident is None:
                    records.append({"context": -1, "empty": True})
                    continue
                context, dist, is_new = ident
                self.dispatch_version.pop(vehicle, None)
                inc_base, inc_adapter = self.adapters.split(parameters_to_ndarrays(fit_res.parameters))
                w = float(fit_res.num_examples) if self.sample_weighting else 1.0
                bases.append(inc_base); base_w.append(w)
                if self.adapters.has_adapters:
                    by_context.setdefault(context, ([], []))
                    by_context[context][0].append(inc_adapter); by_context[context][1].append(w)
                records.append({"context": context, "stat": dist, "opened_new": bool(is_new),
                                "staleness_base": 0.0, "staleness_adapter": 0.0})
            if bases:
                base_shift = self.adapters.set_base_mean(bases, base_w)
                self.base_version += 1
                for context, (arrays, ws) in by_context.items():
                    self.adapters.set_adapter_mean(context, arrays, ws)
                    self.adapter_version[context] = self.adapter_version.get(context, 0) + 1
                self.update_count += len(bases)
                if self.verbose:
                    print(f"  [Round] {len(bases)} uploads | Base shift: {base_shift:.4f} | adapters of contexts "
                          f"{sorted(by_context)}")
            self.last_upload = records[-1] if records else {}
            return records

    # ── per dispatch ───────────────────────────────────────────────────────────

    def _mark_dispatch(self, vehicle: int) -> None:
        self.dispatch_version[vehicle] = (self.base_version, dict(self.adapter_version))

    def params_for_dispatch(self, vehicle: int) -> Parameters:
        """Legacy dispatch: base + the adapter of the vehicle's last known context."""
        with self.lock:
            self._mark_dispatch(vehicle)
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
                self._mark_dispatch(vehicle)
                return self.adapters.compose(self.adapters.default_context()), None
        with self.lock:
            ranked = self.contexts.ranked(signature, label_aware=False)   # pooled: nearest for warm start
            context, dist, is_new = self.contexts.assign_signature(signature)
            self.in_flight[vehicle] = (context, dist, is_new)
            self._mark_dispatch(vehicle)
            self._apply_merges()
            context = self.contexts.resolve(context)
            ranked = [(self.contexts.resolve(c), d) for c, d in ranked]
            served = context
            if context not in self.adapters.adapters:
                served = self.warm_start.get(context)
                if served is None:
                    with_adapter = [c for c, _ in ranked if c in self.adapters.adapters]
                    served = with_adapter[0] if with_adapter else self.adapters.default_context()
                    self.warm_start[context] = served
            self._log_assignment(vehicle, context, dist, is_new)
            return self.adapters.compose(served), context

    def _apply_merges(self) -> None:
        """Contexts merged by the bank (label-aware consolidation): the larger context's adapter
        survives; in-flight jobs, warm starts and versions follow the survivor. Call under lock."""
        for drop, keep in self.contexts.merge_log[self.merges_applied:]:
            had_keep = keep in self.adapters.adapters
            self.adapters.merge(drop, keep)
            if not had_keep and keep in self.adapters.adapters:
                self.adapter_version[keep] = self.adapter_version.get(drop, 0)
            self.adapter_version.pop(drop, None)
            # warm starts: a pending context served with drop's adapter is now served with keep's
            self.warm_start.pop(drop, None)
            self.warm_start = {c: (keep if s == drop else s) for c, s in self.warm_start.items()}
            if keep in self.adapters.adapters:
                self.warm_start.pop(keep, None)
            # in-flight jobs assigned to drop will update keep; their adapter staleness counts the
            # updates keep receives from now on
            for v, job in self.in_flight.items():
                if job is not None and job[0] == drop:
                    self.in_flight[v] = (keep,) + tuple(job[1:])
                    if v in self.dispatch_version:
                        base_v, ad_v = self.dispatch_version[v]
                        ad_v = dict(ad_v)
                        ad_v[keep] = self.adapter_version.get(keep, 0)
                        self.dispatch_version[v] = (base_v, ad_v)
            if self.verbose:
                print(f"  [Context Bank] Merged context {drop} into {keep} (label-aware consolidation)")
            self.merges_applied += 1

    def abandon(self, vehicle: int) -> None:
        """A dispatched vehicle never uploaded (failure): forget its in-flight job."""
        with self.lock:
            self.in_flight.pop(vehicle, None)
            self.dispatch_version.pop(vehicle, None)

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
                label_aware=self.contexts.label_aware,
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
