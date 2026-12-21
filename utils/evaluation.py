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
========================================================================================
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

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

    def default_ctx(self) -> Optional[int]:
        return max(self.adapters.keys()) if self.adapters else None

    def full_params(self, ctx: Optional[int]) -> List[np.ndarray]:
        """Base + adapter `ctx` as one flat state list (falls back to the newest adapter)."""
        if not self.adapters:
            return self.base
        if ctx not in self.adapters:
            ctx = self.default_ctx()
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
    def __init__(
        self,
        model: torch.nn.Module,
        test_loaders: List[DataLoader],
        device: torch.device,
        eval_cfg: Optional[Dict[str, Any]] = None,
        comp_cfg: Optional[Dict[str, Any]] = None,
    ):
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

        self.model = model
        self.test_loaders = test_loaders
        self.device = device
        self.comp_cfg = comp_cfg or {}
        self.vehicle_size = int(eval_cfg.get("vehicle_size", 200))
        if self.vehicle_size < 1:
            raise ValueError("eval.vehicle_size must be >= 1")

        # Per-test-vehicle routing records from the last prototype evaluation (diagnostics only).
        self.last_routing: List[Dict[str, Any]] = []

        state = model.state_dict()
        self.keys = list(state.keys())
        self.dtypes = {k: v.dtype for k, v in state.items()}

        # Fixed, seeded assignment of each phase's test samples to test vehicles. Loaders are
        # unshuffled, so position in the loader identifies the sample.
        rng = np.random.default_rng(int(eval_cfg.get("seed", 42)))
        self.vehicle_of_sample: List[np.ndarray] = []
        self.num_vehicles: List[int] = []
        for loader in test_loaders:
            n = len(loader.dataset)
            vid = np.empty(n, dtype=np.int64)
            vid[rng.permutation(n)] = np.arange(n) // self.vehicle_size
            self.vehicle_of_sample.append(vid)
            self.num_vehicles.append(math.ceil(n / self.vehicle_size))

    # ── helpers ───────────────────────────────────────────────────────────────

    def _load(self, params: List[np.ndarray]) -> None:
        self.model.load_state_dict({
            k: torch.as_tensor(p, dtype=self.dtypes[k], device=self.device)
            for k, p in zip(self.keys, params)
        })

    def evaluate(self, snap: BankSnapshot) -> Dict[str, Tuple[float, Dict[str, float]]]:
        """Returns {mode: (mean_phase_loss, metrics)} for every enabled routing mode."""
        original = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.eval()
        results: Dict[str, Tuple[float, Dict[str, float]]] = {}
        try:
            with torch.no_grad():
                if "oracle" in self.modes:
                    results["oracle"] = self._eval_oracle(snap)
                if "prototype" in self.modes:
                    results["prototype"] = self._eval_prototype(snap)
        finally:
            self.model.load_state_dict(original)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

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

    def _eval_oracle(self, snap: BankSnapshot) -> Tuple[float, Dict[str, float]]:
        P = len(self.test_loaders)
        losses, correct, total = [0.0] * P, [0] * P, [0] * P
        default = snap.default_ctx()

        for p, loader in enumerate(self.test_loaders):
            contexts = sorted(snap.phase_to_context.get(p) or {default})

            if len(contexts) == 1:
                self._load(snap.full_params(contexts[0]))
                for batch in loader:
                    images, labels = unpack_batch(batch, self.device)
                    if images is None:
                        continue
                    out = self.model(images)
                    losses[p] += F.cross_entropy(out, labels, reduction="sum").item()
                    correct[p] += out.argmax(1).eq(labels).sum().item()
                    total[p] += labels.size(0)
                continue

            # Ensemble: average of L2-normalised logits across the phase's contexts.
            acc_logits: List[torch.Tensor] = []
            batch_labels: List[torch.Tensor] = []
            for i, ctx in enumerate(contexts):
                self._load(snap.full_params(ctx))
                b = 0
                for batch in loader:
                    images, labels = unpack_batch(batch, self.device)
                    if images is None:
                        continue
                    out = F.normalize(self.model(images), p=2, dim=1, eps=1e-8)
                    if i == 0:
                        acc_logits.append(out)
                        batch_labels.append(labels)
                    else:
                        acc_logits[b] += out
                    b += 1
            for logits, labels in zip(acc_logits, batch_labels):
                logits = logits / len(contexts)
                losses[p] += F.cross_entropy(logits, labels, reduction="sum").item()
                correct[p] += logits.argmax(1).eq(labels).sum().item()
                total[p] += labels.size(0)

        return self._summarise(losses, correct, total)

    # ── prototype routing (deployment-faithful) ──────────────────────────────

    def _eval_prototype(self, snap: BankSnapshot) -> Tuple[float, Dict[str, float]]:
        P = len(self.test_loaders)
        candidates = sorted(c for c in snap.prototypes if not snap.adapters or c in snap.adapters)
        if not candidates:
            # Nothing in the bank yet: every vehicle receives the default model.
            candidates = [snap.default_ctx()]
        route_by_signature = len(candidates) > 1

        # Per (context, phase): per-sample correctness + loss, per-vehicle feature sums.
        correct = {k: [None] * P for k in candidates}
        loss = {k: [None] * P for k in candidates}
        feat_sum = {k: [None] * P for k in candidates}

        head = find_classifier_module(self.model)
        captured: Dict[str, torch.Tensor] = {}
        hook = head.register_forward_hook(lambda m, inp, out: captured.__setitem__("f", inp[0]))
        try:
            for k in candidates:
                self._load(snap.full_params(k))
                for p, loader in enumerate(self.test_loaders):
                    n = len(loader.dataset)
                    c_arr = np.zeros(n, dtype=bool)
                    l_arr = np.zeros(n, dtype=np.float64)
                    fsum = None
                    offset = 0
                    for batch in loader:
                        images, labels = unpack_batch(batch, self.device)
                        if images is None:
                            continue
                        out = self.model(images)
                        bsz = labels.size(0)
                        sl = slice(offset, offset + bsz)
                        c_arr[sl] = out.argmax(1).eq(labels).cpu().numpy()
                        l_arr[sl] = F.cross_entropy(out, labels, reduction="none").cpu().numpy()
                        if route_by_signature:
                            feats = flatten_features(captured["f"])
                            if fsum is None:
                                fsum = np.zeros((self.num_vehicles[p], feats.shape[1]), dtype=np.float64)
                            np.add.at(fsum, self.vehicle_of_sample[p][sl], feats)
                        offset += bsz
                    correct[k][p], loss[k][p], feat_sum[k][p] = c_arr, l_arr, fsum
        finally:
            hook.remove()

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
                            finalize_prototype(feat_sum[k][p][v] / counts[v], self.comp_cfg),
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
