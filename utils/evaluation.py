"""
utils/evaluation.py
========================================================================================
Evaluation of the shared base + context adapter bank.

Two ways of deciding WHICH adapter a test sample is evaluated with (`eval.routing`):

  oracle     Task-aware upper bound. The test set of phase p is evaluated with every
             context that phase-p training vehicles were routed to (`phase_to_context[p]`),
             ensembling their L2-normalised logits when there is more than one. Uses the
             ground-truth phase label of the test data, which the RSU never has in the
             real scenario. Identical to the original `evaluate_global_model`.

  prototype  Deployment-faithful. Each phase's test set is split into "test vehicles"
             (chunks of `eval.vehicle_size` unlabeled samples). Each vehicle is routed
             exactly as the RSU would route a newly arriving vehicle: by comparing its
             data signature to the context bank (cosine distance) and taking the nearest
             context. Labels are only used afterwards, to score the routed model.

             The signature is computed per candidate context k with model (base + adapter_k),
             because the bank prototype P_k was itself produced by models carrying adapter k
             (LoRA, head and BN statistics change the feature space). The vehicle goes to
             argmin_k d_cos(proto_k(vehicle), P_k). Ties to "self-consistent" routing.

  both       Runs both; `eval.primary` chooses which one feeds the headline metrics.

BatchNorm (client.bn_recalibration): with "arrival" every test vehicle re-estimates the BN running
statistics of each model it evaluates on its own unlabeled chunk first (both modes), as a training
vehicle does when it receives a model. Averaged running statistics do not match averaged weights.
========================================================================================
"""

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from core.training import recalibrate_bn
from utils.compression_utils import find_classifier_module
from utils.prototypes import cosine_distance, finalize_prototype, flatten_features, unpack_batch

ROUTING_MODES = ("oracle", "prototype")


# ──────────────────────────────────────────────────────────────────────────────
# Snapshot of the server state that evaluation needs
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class BankSnapshot:
    """Immutable copy of the RSU state taken under the parameter lock."""
    base: List[np.ndarray]
    adapters: Dict[int, List[np.ndarray]]          # ctx -> adapter arrays (LoRA + head + norm)
    prototypes: Dict[int, np.ndarray]              # ctx -> unit-norm bank prototype
    phase_to_context: Dict[int, Set[int]]          # training-time phase -> contexts used
    base_idx: List[int]
    lora_idx: List[int]
    total_len: int
    states: Dict[int, Any] = field(default_factory=dict)      # ctx -> ContextState (signature path)
    rule: str = "cosine"
    warm_start: Dict[int, int] = field(default_factory=dict)  # ctx without adapter -> served adapter
    assignment_counts: Dict[Tuple[int, int], int] = field(default_factory=dict)  # (ctx, phase) -> uploads

    def default_ctx(self) -> Optional[int]:
        return max(self.adapters.keys()) if self.adapters else None

    def full_params(self, ctx: Optional[int]) -> List[np.ndarray]:
        """Base + adapter `ctx` as one flat state list (falls back to the newest adapter)."""
        if not self.adapters:
            return self.base
        if ctx not in self.adapters:
            ctx = self.warm_start.get(ctx, self.default_ctx())
        combined: List[Optional[np.ndarray]] = [None] * self.total_len
        for i, val in zip(self.base_idx, self.base):
            combined[i] = val
        for i, val in zip(self.lora_idx, self.adapters[ctx]):
            combined[i] = val
        return combined  # type: ignore[return-value]


# ──────────────────────────────────────────────────────────────────────────────
# Continual-learning metric tracker (one per routing mode)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CLTracker:
    """BWT / FWT / avg-seen-accuracy, with the same definitions the runner used before."""
    num_phases: int
    initial_acc: List[float] = field(default_factory=list)
    max_acc: List[float] = field(default_factory=list)
    seen: Set[int] = field(default_factory=set)

    def __post_init__(self):
        self.max_acc = [0.0] * self.num_phases

    def set_initial(self, phase_accs: List[float]) -> None:
        self.initial_acc = list(phase_accs)

    def update(self, current_phase: int, phase_accs: List[float]) -> Dict[str, float]:
        self.seen.add(current_phase)
        self.max_acc[current_phase] = max(self.max_acc[current_phase], phase_accs[current_phase])
        bwt, fwt = 0.0, 0.0
        if current_phase > 0:
            bwt = sum(phase_accs[p] - self.max_acc[p] for p in range(current_phase)) / current_phase
        if current_phase < self.num_phases - 1 and self.initial_acc:
            future = range(current_phase + 1, self.num_phases)
            fwt = sum(phase_accs[p] - self.initial_acc[p] for p in future) / len(future)
        avg_seen = sum(phase_accs[p] for p in self.seen) / len(self.seen)
        return {"bwt": bwt, "fwt": fwt, "avg_seen_acc": avg_seen}


# ──────────────────────────────────────────────────────────────────────────────
# Evaluator
# ──────────────────────────────────────────────────────────────────────────────

class Evaluator:
    """Evaluates a BankSnapshot on the per-phase test sets.

    Each phase's test set is cut into fixed, seeded "test vehicles" of `eval.vehicle_size` samples.
    With bn_recalibration="arrival" every test vehicle re-estimates the BatchNorm running statistics
    of the model it receives on its own (unlabeled) chunk before predicting - in both routing modes,
    exactly like a training vehicle does on arrival. With "off" the aggregated statistics are used.
    The test sets are read once and kept on the evaluation device."""

    def __init__(
        self,
        model: torch.nn.Module,
        test_loaders: List[DataLoader],
        device: torch.device,
        eval_cfg: Optional[Dict[str, Any]] = None,
        comp_cfg: Optional[Dict[str, Any]] = None,
        bn_recalibration: str = "off",
        signature_fn: Optional[Callable[[torch.Tensor], Any]] = None,
    ):
        """signature_fn (context.signature=pretrained): images -> Signature from the fixed context
        encoder. Prototype routing then routes each test vehicle by that signature, exactly as an
        arriving training vehicle is routed, and evaluates it with the routed context only."""
        eval_cfg = eval_cfg or {}
        routing = str(eval_cfg.get("routing", "both")).lower()
        if routing == "both":
            self.modes = list(ROUTING_MODES)
        elif routing in ROUTING_MODES:
            self.modes = [routing]
        else:
            raise ValueError(f"eval.routing must be one of {ROUTING_MODES + ('both',)}, got '{routing}'")

        self.primary = str(eval_cfg.get("primary", self.modes[0])).lower()
        if self.primary not in self.modes:
            raise ValueError(f"eval.primary='{self.primary}' is not among the enabled modes {self.modes}")
        if bn_recalibration not in ("arrival", "off"):
            raise ValueError(f"bn_recalibration must be 'arrival' or 'off', got '{bn_recalibration}'")

        self.model = model
        self.device = device
        self.comp_cfg = comp_cfg or {}
        self.bn_recalibration = bn_recalibration
        self.batch_size = int(eval_cfg.get("batch_size", 128))
        self.vehicle_size = int(eval_cfg.get("vehicle_size", 200))
        if self.vehicle_size < 1:
            raise ValueError("eval.vehicle_size must be >= 1")
        self.oracle_ensemble = str(eval_cfg.get("oracle_ensemble", "l2")).lower()
        if self.oracle_ensemble not in ("l2", "raw", "top"):
            raise ValueError(f"eval.oracle_ensemble must be l2, raw or top, got '{self.oracle_ensemble}'")

        # Per-test-vehicle routing records from the last prototype evaluation (diagnostics only).
        self.last_routing: List[Dict[str, Any]] = []

        state = model.state_dict()
        self.keys = list(state.keys())
        self.dtypes = {k: v.dtype for k, v in state.items()}

        # Test data, read once (loaders are unshuffled and deterministic).
        self.images: List[torch.Tensor] = []
        self.labels: List[torch.Tensor] = []
        for loader in test_loaders:
            xs, ys = [], []
            for batch in loader:
                x, y = unpack_batch(batch, self.device)
                if x is not None:
                    xs.append(x)
                    ys.append(y)
            self.images.append(torch.cat(xs) if xs else torch.empty(0, device=self.device))
            self.labels.append(torch.cat(ys) if ys else torch.empty(0, dtype=torch.long, device=self.device))

        # Fixed, seeded assignment of each phase's test samples to test vehicles.
        rng = np.random.default_rng(int(eval_cfg.get("seed", 42)))
        self.vehicle_of_sample: List[np.ndarray] = []
        self.vehicle_samples: List[List[torch.Tensor]] = []
        self.num_vehicles: List[int] = []
        for labels in self.labels:
            n = int(labels.size(0))
            vid = np.empty(n, dtype=np.int64)
            vid[rng.permutation(n)] = np.arange(n) // self.vehicle_size
            nv = math.ceil(n / self.vehicle_size)
            self.vehicle_of_sample.append(vid)
            self.vehicle_samples.append([
                torch.as_tensor(np.flatnonzero(vid == v), device=self.device) for v in range(nv)
            ])
            self.num_vehicles.append(nv)

        # Fixed-encoder signatures of every test vehicle (the encoder never changes: computed once).
        self.signature_fn = signature_fn
        self.test_signatures: List[List[Any]] = []
        if signature_fn is not None:
            for p, chunks in enumerate(self.vehicle_samples):
                self.test_signatures.append([signature_fn(self.images[p][idx]) if idx.numel() else None
                                             for idx in chunks])

    @property
    def num_phases(self) -> int:
        return len(self.labels)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _load(self, params: List[np.ndarray]) -> None:
        self.model.load_state_dict({
            k: torch.as_tensor(p, dtype=self.dtypes[k], device=self.device)
            for k, p in zip(self.keys, params)
        })

    def _forward(self, x: torch.Tensor, want_features: bool) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
        """Eval-mode logits (and classifier-input features) for x, in eval.batch_size chunks."""
        logits, feats = [], []
        for chunk in x.split(self.batch_size):
            logits.append(self.model(chunk))
            if want_features:
                feats.append(flatten_features(self._captured["f"]))
        return torch.cat(logits), (np.concatenate(feats) if want_features else None)

    def _phase_outputs(self, p: int, want_features: bool, vehicles: Optional[Set[int]] = None
                       ) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
        """Logits of the test samples of phase p under the loaded model, and (optionally) each
        test vehicle's mean classifier-input feature. With bn_recalibration=arrival each test
        vehicle first re-estimates the BN statistics on its own chunk. `vehicles` restricts the
        work to those test vehicles (other rows of the logits are left at zero)."""
        x = self.images[p]
        n, nv = x.size(0), self.num_vehicles[p]
        vehicle_feat: Optional[np.ndarray] = None
        if vehicles is not None and self.bn_recalibration == "off":
            idx = torch.cat([self.vehicle_samples[p][v] for v in sorted(vehicles)])
            lv, _ = self._forward(x[idx], False)
            logits = torch.zeros((n, lv.size(1)), dtype=lv.dtype, device=lv.device)
            logits[idx] = lv
            return logits, None
        if self.bn_recalibration == "off":
            logits, feats = self._forward(x, want_features)
            if want_features:
                vehicle_feat = np.zeros((nv, feats.shape[1]), dtype=np.float64)
                np.add.at(vehicle_feat, self.vehicle_of_sample[p], feats)
                vehicle_feat /= np.maximum(np.bincount(self.vehicle_of_sample[p], minlength=nv), 1)[:, None]
            return logits, vehicle_feat

        logits = None
        for v, idx in enumerate(self.vehicle_samples[p]):
            if idx.numel() == 0 or (vehicles is not None and v not in vehicles):
                continue
            xv = x[idx]
            recalibrate_bn(self.model, xv.split(self.vehicle_size), self.device)
            self.model.eval()
            lv, fv = self._forward(xv, want_features)
            if logits is None:
                logits = torch.zeros((n, lv.size(1)), dtype=lv.dtype, device=lv.device)
            logits[idx] = lv
            if want_features:
                if vehicle_feat is None:
                    vehicle_feat = np.zeros((nv, fv.shape[1]), dtype=np.float64)
                vehicle_feat[v] = fv.mean(axis=0)
        return logits, vehicle_feat

    def evaluate(self, snap: BankSnapshot) -> Dict[str, Tuple[float, Dict[str, float]]]:
        """Returns {mode: (mean_phase_loss, metrics)} for every enabled routing mode."""
        original = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        was_training = self.model.training
        self.model.eval()
        results: Dict[str, Tuple[float, Dict[str, float]]] = {}
        head = find_classifier_module(self.model)
        self._captured: Dict[str, torch.Tensor] = {}
        hook = head.register_forward_hook(lambda m, inp, out: self._captured.__setitem__("f", inp[0]))
        try:
            with torch.no_grad():
                outputs = self._compute_outputs(snap)
                if "oracle" in self.modes:
                    results["oracle"] = self._eval_oracle(snap, outputs)
                if "prototype" in self.modes:
                    results["prototype"] = self._eval_prototype(snap, outputs)
        finally:
            hook.remove()
            self.model.load_state_dict(original)
            self.model.train(was_training)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

    def _oracle_contexts(self, snap: BankSnapshot, p: int) -> List[Any]:
        contexts = sorted(snap.phase_to_context.get(p) or {snap.default_ctx()})
        if self.oracle_ensemble == "top" and len(contexts) > 1:
            # the context that received most of phase p's training uploads (lowest id on ties)
            contexts = [max(contexts, key=lambda c: (snap.assignment_counts.get((c, p), 0), -c))]
        return contexts

    def _prototype_candidates(self, snap: BankSnapshot) -> List[Any]:
        candidates = sorted(c for c in snap.prototypes if not snap.adapters or c in snap.adapters)
        # Nothing in the bank yet: every vehicle receives the default model.
        return candidates or [snap.default_ctx()]

    def _compute_outputs(self, snap: BankSnapshot) -> Dict[Tuple[Any, int], Tuple[torch.Tensor, Optional[np.ndarray]]]:
        """(context, phase) -> (logits, per-vehicle features) for every pair a mode needs; each
        context's model is loaded once."""
        # need[k][p] = [want features, set of test vehicles or None for all]
        need: Dict[Any, Dict[int, list]] = {}

        def add(k, p, want_feat=False, vehicles=None):
            entry = need.setdefault(k, {}).setdefault(p, [False, set()])
            entry[0] = entry[0] or want_feat
            if vehicles is None or entry[1] is None:
                entry[1] = None
            else:
                entry[1] |= set(vehicles)

        if "oracle" in self.modes:
            for p in range(self.num_phases):
                for k in self._oracle_contexts(snap, p):
                    add(k, p)
        self._routes = None
        if "prototype" in self.modes:
            if self.signature_fn is not None:
                self._routes = self._signature_routes(snap)
                for p, routed in enumerate(self._routes):
                    for v, (k, _, _) in enumerate(routed):
                        if self.vehicle_samples[p][v].numel():
                            add(k, p, vehicles=[v])
            else:
                candidates = self._prototype_candidates(snap)
                want_feat = len(candidates) > 1
                for k in candidates:
                    for p in range(self.num_phases):
                        add(k, p, want_feat)
        outputs = {}
        for k in sorted(need, key=lambda c: (c is None, c)):
            self._load(snap.full_params(k))
            self.model.eval()
            for p, (want_feat, vehicles) in sorted(need[k].items()):
                outputs[(k, p)] = self._phase_outputs(p, want_feat, vehicles)
        return outputs

    def _signature_routes(self, snap: BankSnapshot) -> List[List[Tuple[Any, float, float]]]:
        """Per phase, per test vehicle: (routed context, statistic, margin to the runner-up)."""
        from core.signature import statistic
        routes = []
        contexts = sorted(snap.states)
        for sigs in self.test_signatures:
            row = []
            for sig in sigs:
                if sig is None or not contexts:
                    row.append((snap.default_ctx(), float("nan"), float("nan")))
                    continue
                stats = np.array([statistic(snap.rule, sig, snap.states[c]) for c in contexts])
                order = np.argsort(stats)
                margin = float(stats[order[1]] - stats[order[0]]) if len(order) > 1 else float("nan")
                row.append((contexts[int(order[0])], float(stats[order[0]]), margin))
            routes.append(row)
        return routes

    @staticmethod
    def _summarise(phase_losses, phase_correct, phase_total) -> Tuple[float, Dict[str, float]]:
        metrics = {
            f"phase_{p}_accuracy": phase_correct[p] / max(phase_total[p], 1)
            for p in range(len(phase_total))
        }
        metrics["accuracy"] = sum(phase_correct) / max(sum(phase_total), 1)
        mean_loss = sum(l / max(t, 1) for l, t in zip(phase_losses, phase_total)) / max(len(phase_total), 1)
        return mean_loss, metrics

    # ── oracle routing (task-aware upper bound) ──────────────────────────────

    def _eval_oracle(self, snap: BankSnapshot, outputs) -> Tuple[float, Dict[str, float]]:
        P = self.num_phases
        losses, correct, total = [0.0] * P, [0] * P, [0] * P
        for p in range(P):
            labels = self.labels[p]
            if labels.numel() == 0:
                continue
            contexts = self._oracle_contexts(snap, p)
            if len(contexts) == 1:
                logits = outputs[(contexts[0], p)][0]
            elif self.oracle_ensemble == "l2":
                # Ensemble: average of L2-normalised logits across the phase's contexts.
                logits = sum(F.normalize(outputs[(k, p)][0], p=2, dim=1, eps=1e-8) for k in contexts) / len(contexts)
            else:  # raw
                logits = sum(outputs[(k, p)][0] for k in contexts) / len(contexts)
            losses[p] = F.cross_entropy(logits, labels, reduction="sum").item()
            correct[p] = int(logits.argmax(1).eq(labels).sum().item())
            total[p] = int(labels.size(0))
        return self._summarise(losses, correct, total)

    # ── prototype routing (deployment-faithful) ──────────────────────────────

    def _eval_prototype(self, snap: BankSnapshot, outputs) -> Tuple[float, Dict[str, float]]:
        if self._routes is not None:
            return self._eval_signature_routing(snap, outputs)
        P = self.num_phases
        candidates = self._prototype_candidates(snap)
        route_by_signature = len(candidates) > 1

        # Per (context, phase): per-sample correctness + loss; per-vehicle mean feature.
        correct = {k: [None] * P for k in candidates}
        loss = {k: [None] * P for k in candidates}
        vfeat = {k: [None] * P for k in candidates}
        for k in candidates:
            for p in range(P):
                logits, feats = outputs[(k, p)]
                labels = self.labels[p]
                correct[k][p] = logits.argmax(1).eq(labels).cpu().numpy()
                loss[k][p] = F.cross_entropy(logits, labels, reduction="none").double().cpu().numpy()
                vfeat[k][p] = feats

        losses, n_correct, n_total = [0.0] * P, [0] * P, [0] * P
        metrics: Dict[str, float] = {}
        routed_hits, routed_scored = 0, 0
        usage = {k: 0 for k in candidates}
        newest = max(candidates) if candidates[0] is not None else None
        records: List[Dict[str, Any]] = []
        best_correct = 0   # accuracy if every vehicle got the single best context in the bank

        for p in range(P):
            vid = self.vehicle_of_sample[p]
            counts = np.bincount(vid, minlength=self.num_vehicles[p])
            trained_ctx = snap.phase_to_context.get(p, set())
            hits = 0
            for v in range(self.num_vehicles[p]):
                if counts[v] == 0:
                    continue
                if route_by_signature:
                    dists = [
                        cosine_distance(
                            finalize_prototype(vfeat[k][p][v], self.comp_cfg),
                            snap.prototypes[k],
                        )
                        for k in candidates
                    ]
                    k_star = candidates[int(np.argmin(dists))]
                else:
                    dists = [float("nan")]
                    k_star = candidates[0]
                usage[k_star] += 1
                hits += int(k_star in trained_ctx)
                mask = vid == v
                v_correct = {k: int(correct[k][p][mask].sum()) for k in candidates}
                n_correct[p] += v_correct[k_star]
                losses[p] += float(loss[k_star][p][mask].sum())
                n_total[p] += int(counts[v])
                best_correct += max(v_correct.values())

                # ── diagnostics (no effect on routing) ──
                order = np.argsort(dists) if route_by_signature else [0]
                correct_ds = [dists[candidates.index(c)] for c in trained_ctx if c in candidates] if route_by_signature else []
                records.append({
                    "phase": p,
                    "vehicle": v,
                    "size": int(counts[v]),
                    "routed": k_star,
                    "hit": int(k_star in trained_ctx) if trained_ctx else -1,
                    "routed_newest": int(k_star == newest),
                    "dist_routed": float(dists[order[0]]),
                    "margin": float(dists[order[1]] - dists[order[0]]) if len(order) > 1 else float("nan"),
                    "dist_correct": float(min(correct_ds)) if correct_ds else float("nan"),
                    "acc_routed": v_correct[k_star] / counts[v],
                    "acc_best": max(v_correct.values()) / counts[v],
                    **{f"dist_ctx{k}": float(dists[i]) for i, k in enumerate(candidates) if route_by_signature},
                })

            # Routing accuracy is only defined for phases the RSU has already trained on.
            if trained_ctx:
                n_v = int((counts > 0).sum())
                metrics[f"phase_{p}_routing_acc"] = hits / max(n_v, 1)
                routed_hits += hits
                routed_scored += n_v

        mean_loss, acc_metrics = self._summarise(losses, n_correct, n_total)
        metrics.update(acc_metrics)
        if routed_scored:
            metrics["routing_acc"] = routed_hits / routed_scored
        metrics["contexts_used"] = float(sum(1 for c in usage.values() if c > 0))

        # Diagnostics: where does the routing gap come from?
        metrics["best_context_accuracy"] = best_correct / max(sum(n_total), 1)
        metrics["routed_to_newest_frac"] = float(np.mean([r["routed_newest"] for r in records])) if records else 0.0
        if route_by_signature:
            seen = [r for r in records if r["hit"] >= 0]
            metrics["routing_margin_mean"] = float(np.nanmean([r["margin"] for r in records]))
            metrics["dist_routed_mean"] = float(np.mean([r["dist_routed"] for r in records]))
            if seen:
                metrics["dist_correct_mean"] = float(np.nanmean([r["dist_correct"] for r in seen]))
        self.last_routing = records
        return mean_loss, metrics

    def _eval_signature_routing(self, snap: BankSnapshot, outputs) -> Tuple[float, Dict[str, float]]:
        """Every test vehicle is routed by its fixed-encoder signature and scored with that context."""
        P = self.num_phases
        losses, n_correct, n_total = [0.0] * P, [0] * P, [0] * P
        metrics: Dict[str, float] = {}
        records: List[Dict[str, Any]] = []
        usage: Dict[Any, int] = {}
        newest = max(snap.states) if snap.states else None
        routed_hits, routed_scored = 0, 0
        for p in range(P):
            labels = self.labels[p]
            trained_ctx = snap.phase_to_context.get(p, set())
            hits, scored = 0, 0
            for v, (k, stat, margin) in enumerate(self._routes[p]):
                idx = self.vehicle_samples[p][v]
                if idx.numel() == 0:
                    continue
                logits = outputs[(k, p)][0][idx]
                y = labels[idx]
                c = int(logits.argmax(1).eq(y).sum().item())
                n_correct[p] += c
                n_total[p] += int(idx.numel())
                losses[p] += F.cross_entropy(logits, y, reduction="sum").item()
                usage[k] = usage.get(k, 0) + 1
                hit = int(k in trained_ctx) if trained_ctx else -1
                if trained_ctx:
                    hits += hit
                    scored += 1
                records.append({"phase": p, "vehicle": v, "size": int(idx.numel()), "routed": k, "hit": hit,
                                "routed_newest": int(k == newest), "dist_routed": stat, "margin": margin,
                                "dist_correct": float("nan"), "acc_routed": c / idx.numel(),
                                "acc_best": float("nan")})
            if trained_ctx:
                metrics[f"phase_{p}_routing_acc"] = hits / max(scored, 1)
                routed_hits += hits
                routed_scored += scored
        mean_loss, acc_metrics = self._summarise(losses, n_correct, n_total)
        metrics.update(acc_metrics)
        if routed_scored:
            metrics["routing_acc"] = routed_hits / routed_scored
        metrics["contexts_used"] = float(len(usage))
        metrics["routed_to_newest_frac"] = float(np.mean([r["routed_newest"] for r in records])) if records else 0.0
        finite = [r["margin"] for r in records if np.isfinite(r["margin"])]
        if finite:
            metrics["routing_margin_mean"] = float(np.mean(finite))
        stats = [r["dist_routed"] for r in records if np.isfinite(r["dist_routed"])]
        if stats:
            metrics["dist_routed_mean"] = float(np.mean(stats))
        self.last_routing = records
        return mean_loss, metrics
