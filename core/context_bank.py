"""Context identification: the RSU's bank of contexts.

Two entry points:
  assign_signature(sig)   context.signature=pretrained: a vehicle's fixed-encoder Signature
                          (core/signature.py), decided when the vehicle ARRIVES. The nearest context
                          by context.rule (t2 | cosine) is taken if the statistic is within the
                          threshold (t2: <= k, cosine: < threshold) and its statistics absorb the
                          signature; otherwise a new context is opened.
  assign(prototype)       context.signature=trained (legacy): an uploaded prototype from the
                          vehicle's trained model, L2-normalised, cosine distance, merged into the
                          nearest context (distance < threshold; EMA update on the unit sphere) or
                          used to open a new context. Nothing here uses phase labels for decisions;
phases are only *recorded* (phase_to_context, assignment counts) for evaluation and analysis.

Label-aware mode (context.label_aware.enabled, optional; core/signature.py): with per-class
statistics in the signature, assign_signature compares by classcond_t2 (the class mix cancels)
instead of the pooled t2, and every merge_every arrivals two contexts sharing classes merge when
pair_t2 <= k (the larger survives; merges() reports them so the RSU merges the adapters).

Ablations:
  enabled=False    (context.enabled)            every signature / prototype goes to context 0
                                                (the statistic is still computed, for logging only)
  normalize=False  (context.prototype.normalize) legacy path: raw prototypes, no renormalisation
                                                after the EMA merge (rule=cosine)
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from core.signature import ContextState, Signature, classcond_t2, pair_t2, statistic
from utils.prototypes import cosine_distance, server_normalize


class ContextBank:
    def __init__(self, threshold: float, ema: float, num_phases: int, rule: str = "cosine", k: float = 4.0,
                 enabled: bool = True, normalize: bool = True, label_aware: bool = False, merge_every: int = 5):
        if rule not in ("cosine", "t2"):
            raise ValueError(f"Unknown context rule '{rule}'")
        self.threshold = float(threshold) if threshold is not None else float("nan")
        self.ema = float(ema)
        self.num_phases = num_phases
        self.rule = rule
        self.k = float(k)
        self.enabled = bool(enabled)
        self.normalize = bool(normalize)
        self.prototypes: Dict[int, np.ndarray] = {}        # legacy path (assign)
        self.states: Dict[int, ContextState] = {}          # signature path (assign_signature)
        self.next_id = 0
        self.label_aware = bool(label_aware)
        if self.label_aware and rule != "t2":
            raise ValueError("context.label_aware needs context.rule=t2")
        self.merge_every = int(merge_every)
        self.arrivals = 0
        self.alias: Dict[int, int] = {}                    # merged-away context -> survivor
        self.merge_log: List[Tuple[int, int]] = []         # (dropped, kept), in order
        # Bookkeeping only (never used to make routing decisions):
        self.phase_to_context: Dict[int, Set[int]] = {p: set() for p in range(num_phases)}
        self.assignment_counts: Dict[Tuple[int, int], int] = {}   # (context, phase) -> uploads
        # (context, phase, distance to nearest bank prototype or None, opened a new context?)
        self.upload_log: List[Tuple[int, int, Optional[float], bool]] = []

    def __len__(self) -> int:
        """Contexts currently held (opened minus merged away)."""
        return self.next_id - len(self.alias)

    def resolve(self, ctx: int) -> int:
        """The context a (possibly merged-away) id now belongs to."""
        while ctx in self.alias:
            ctx = self.alias[ctx]
        return ctx

    # ── signature path (fixed encoder, decided on arrival) ────────────────────

    def is_novel(self, stat: float) -> bool:
        return stat > self.k if self.rule == "t2" else stat >= self.threshold

    def ranked(self, sig: Signature, label_aware: Optional[bool] = None) -> List[Tuple[int, float]]:
        """[(context, statistic)] nearest first (label-aware statistic when the mode is on and the
        signature carries class statistics, unless label_aware=False)."""
        use_classes = self.label_aware if label_aware is None else label_aware
        if use_classes and sig.classes:
            scores = [(c, classcond_t2(sig, st)) for c, st in self.states.items()]
        else:
            scores = [(c, statistic(self.rule, sig, st)) for c, st in self.states.items()]
        return sorted(scores, key=lambda cs: cs[1])

    def assign_signature(self, sig: Signature) -> Tuple[int, Optional[float], bool]:
        """Returns (context, statistic to the nearest context or None, is_new)."""
        ranked = self.ranked(sig)
        if not ranked:
            out = self._open_state(sig), None, True
            self._after_arrival()
            return out
        ctx, stat = ranked[0]
        if not self.enabled:
            ctx, stat = 0, dict(ranked)[0]
        elif self.is_novel(stat):
            out = self._open_state(sig), (stat if np.isfinite(stat) else None), True
            self._after_arrival()
            return out
        self.states[ctx].merge(sig, self.ema, self.normalize)
        self.states[ctx].add_classes(sig)
        self._after_arrival()
        return ctx, stat, False

    def _after_arrival(self) -> None:
        self.arrivals += 1
        if self.label_aware and self.enabled and self.merge_every > 0 and self.arrivals % self.merge_every == 0:
            self.consolidate()

    def consolidate(self) -> List[Tuple[int, int]]:
        """Merges every pair of contexts that share classes and pass pair_t2 <= k, repeatedly; the
        context with more samples survives. Returns the (dropped, kept) pairs of this call."""
        done = []
        while True:
            ids = sorted(self.states)
            pair = None
            for i, a in enumerate(ids):
                for b in ids[i + 1:]:
                    if pair_t2(self.states[a], self.states[b]) <= self.k:
                        pair = (a, b)
                        break
                if pair:
                    break
            if pair is None:
                return done
            a, b = pair
            keep, drop = (a, b) if self.states[a].n >= self.states[b].n else (b, a)
            self.states[keep].absorb(self.states.pop(drop))
            self.alias[drop] = keep
            self.merge_log.append((drop, keep))
            # bookkeeping follows the merge (scoring only)
            for p, ctxs in self.phase_to_context.items():
                if drop in ctxs:
                    ctxs.discard(drop)
                    ctxs.add(keep)
            for (c, p) in [k for k in self.assignment_counts if k[0] == drop]:
                n = self.assignment_counts.pop((c, p))
                self.assignment_counts[(keep, p)] = self.assignment_counts.get((keep, p), 0) + n
            done.append((drop, keep))

    def _open_state(self, sig: Signature) -> int:
        ctx = self.next_id
        self.states[ctx] = ContextState.from_signature(sig)
        self.next_id += 1
        return ctx

    # ── legacy path (trained-model prototype, decided on upload) ──────────────

    def assign(self, prototype: np.ndarray) -> Tuple[int, Optional[float], bool]:
        """Training-time assignment. Returns (context, min distance or None, is_new)."""
        proto = self._receive(prototype)

        if not self.prototypes:
            return self._open(proto), None, True

        keys = list(self.prototypes.keys())
        distances = [cosine_distance(proto, self.prototypes[k]) for k in keys]
        min_dist = min(distances)
        closest = keys[distances.index(min_dist)]
        if not self.enabled:
            closest, min_dist = 0, distances[keys.index(0)]

        if min_dist < self.threshold or not self.enabled:
            updated = self.ema * self.prototypes[closest] + (1.0 - self.ema) * proto
            norm = np.linalg.norm(updated)
            self.prototypes[closest] = updated / norm if self.normalize and norm > 1e-8 else updated
            return closest, min_dist, False
        return self._open(proto), min_dist, True

    def route(self, prototype: np.ndarray) -> Optional[int]:
        """Lookup only: nearest context, never creates or updates one (None if the bank is empty)."""
        if not self.prototypes:
            return None
        proto = self._receive(prototype)
        keys = list(self.prototypes.keys())
        return keys[int(np.argmin([cosine_distance(proto, self.prototypes[k]) for k in keys]))]

    def record(self, context: int, phase: int, distance: Optional[float] = None, is_new: bool = False) -> None:
        """Logs which training phase an upload assigned to `context` came from (bookkeeping only)."""
        context = self.resolve(context)
        self.phase_to_context.setdefault(phase, set()).add(context)
        self.assignment_counts[(context, phase)] = self.assignment_counts.get((context, phase), 0) + 1
        self.upload_log.append((context, phase, distance, is_new))

    def upload_distance_stats(self) -> Dict[str, float]:
        """Mean statistic (t2 or cosine distance) of uploads that joined a context, and of uploads
        that opened one (to the nearest existing context). The training-side reference for the
        test vehicles' routing/stat_mean."""
        merged = [d for _, _, d, new in self.upload_log if not new and d is not None]
        opened = [d for _, _, d, new in self.upload_log if new and d is not None]
        out = {}
        if merged:
            out["upload_stat_merged_mean"] = float(np.mean(merged))
        if opened:
            out["upload_stat_opened_mean"] = float(np.mean(opened))
        return out

    def assignment_matrix(self) -> Tuple[List[int], np.ndarray]:
        """(context ids, counts[context, phase]) of training uploads."""
        contexts = sorted({c for c, _ in self.assignment_counts} | set(self.prototypes) | set(self.states))
        mat = np.zeros((len(contexts), self.num_phases), dtype=np.int64)
        for (c, p), n in self.assignment_counts.items():
            mat[contexts.index(c), p] = n
        return contexts, mat

    def _receive(self, prototype: np.ndarray) -> np.ndarray:
        proto = np.asarray(prototype, dtype=np.float32)
        return server_normalize(proto) if self.normalize else proto

    def _open(self, proto: np.ndarray) -> int:
        ctx = self.next_id
        self.prototypes[ctx] = proto
        self.next_id += 1
        return ctx
