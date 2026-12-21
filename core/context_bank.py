"""Context identification: the RSU's bank of context prototypes.

An incoming (client-transformed) prototype is L2-normalised, compared to every bank prototype by
cosine distance, and either merged into the nearest context (distance < threshold; EMA update on
the unit sphere) or used to open a new context. Nothing here uses phase labels for decisions;
phases are only *recorded* (phase_to_context, assignment counts) for evaluation and analysis.
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from utils.prototypes import cosine_distance, server_normalize


class ContextBank:
    def __init__(self, threshold: float, ema: float, num_phases: int):
        self.threshold = float(threshold)
        self.ema = float(ema)
        self.num_phases = num_phases
        self.prototypes: Dict[int, np.ndarray] = {}
        self.next_id = 0
        # Bookkeeping only (never used to make routing decisions):
        self.phase_to_context: Dict[int, Set[int]] = {p: set() for p in range(num_phases)}
        self.assignment_counts: Dict[Tuple[int, int], int] = {}   # (context, phase) -> uploads
        # (context, phase, distance to nearest bank prototype or None, opened a new context?)
        self.upload_log: List[Tuple[int, int, Optional[float], bool]] = []

    def __len__(self) -> int:
        return len(self.prototypes)

    def assign(self, prototype: np.ndarray) -> Tuple[int, Optional[float], bool]:
        """Training-time assignment. Returns (context, min distance or None, is_new)."""
        proto = server_normalize(np.asarray(prototype, dtype=np.float32))

        if not self.prototypes:
            return self._open(proto), None, True

        keys = list(self.prototypes.keys())
        distances = [cosine_distance(proto, self.prototypes[k]) for k in keys]
        min_dist = min(distances)
        closest = keys[distances.index(min_dist)]

        if min_dist < self.threshold:
            updated = self.ema * self.prototypes[closest] + (1.0 - self.ema) * proto
            norm = np.linalg.norm(updated)
            self.prototypes[closest] = updated / norm if norm > 1e-8 else updated
            return closest, min_dist, False
        return self._open(proto), min_dist, True

    def route(self, prototype: np.ndarray) -> Optional[int]:
        """Lookup only: nearest context, never creates or updates one (None if the bank is empty)."""
        if not self.prototypes:
            return None
        proto = server_normalize(np.asarray(prototype, dtype=np.float32))
        keys = list(self.prototypes.keys())
        return keys[int(np.argmin([cosine_distance(proto, self.prototypes[k]) for k in keys]))]

    def record(self, context: int, phase: int, distance: Optional[float] = None, is_new: bool = False) -> None:
        """Logs which training phase an upload assigned to `context` came from (bookkeeping only)."""
        self.phase_to_context.setdefault(phase, set()).add(context)
        self.assignment_counts[(context, phase)] = self.assignment_counts.get((context, phase), 0) + 1
        self.upload_log.append((context, phase, distance, is_new))

    def upload_distance_stats(self) -> Dict[str, float]:
        """Mean distance of merged uploads to their context, and of context-opening uploads to the
        nearest existing context. The training-side reference for test-vehicle distances."""
        merged = [d for _, _, d, new in self.upload_log if not new and d is not None]
        opened = [d for _, _, d, new in self.upload_log if new and d is not None]
        out = {}
        if merged:
            out["merge_dist_mean"] = float(np.mean(merged))
        if opened:
            out["open_dist_mean"] = float(np.mean(opened))
        return out

    def assignment_matrix(self) -> Tuple[List[int], np.ndarray]:
        """(context ids, counts[context, phase]) of training uploads."""
        contexts = sorted({c for c, _ in self.assignment_counts} | set(self.prototypes))
        mat = np.zeros((len(contexts), self.num_phases), dtype=np.int64)
        for (c, p), n in self.assignment_counts.items():
            mat[contexts.index(c), p] = n
        return contexts, mat

    def _open(self, proto: np.ndarray) -> int:
        ctx = self.next_id
        self.prototypes[ctx] = proto
        self.next_id += 1
        return ctx
