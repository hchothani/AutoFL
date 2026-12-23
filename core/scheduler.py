"""Which vehicle the RSU serves next.

Uses Python's global `random` (seeded by utils.seeding) so the selection stream is reproducible.
"""

import math
import random
from typing import Dict, List


class VehicleScheduler:
    STRATEGIES = ("round_robin", "random", "data_weighted", "loss_weighted")

    def __init__(self, strategy: str, num_vehicles: int, temperature: float = 1.0):
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Unknown scheduler strategy '{strategy}'")
        self.strategy = strategy
        self.temperature = temperature
        self.registry: Dict[int, Dict[str, float]] = {i: {"data": 1.0, "loss": 1.0} for i in range(num_vehicles)}
        self.available: List[int] = list(range(num_vehicles))
        self.seen = set()

    def has_available(self) -> bool:
        return bool(self.available)

    def next(self) -> int:
        """Removes and returns the next vehicle to dispatch."""
        if not self.available:
            raise ValueError("No vehicles available to schedule.")
        if self.strategy == "round_robin":
            selected = self.available.pop(0)
        elif self.strategy == "random":  # uniform over idle vehicles (round-robin ablation)
            selected = self.available.pop(random.randrange(len(self.available)))
        else:
            if self.strategy == "data_weighted":
                weights = [self.registry[c]["data"] for c in self.available]
            else:  # loss_weighted: softmax over last reported losses
                losses = [self.registry[c]["loss"] for c in self.available]
                top = max(losses)
                weights = [math.exp((l - top) / self.temperature) for l in losses]
            selected = random.choices(self.available, weights=weights, k=1)[0]
            self.available.remove(selected)
        self.seen.add(selected)
        return selected

    def release(self, vehicle: int, num_examples: int = None, loss: float = None) -> None:
        """Vehicle finished (or failed): back in the pool, with fresh stats if it reported any."""
        if num_examples is not None:
            self.registry[vehicle]["data"] = num_examples
        if loss is not None:
            self.registry[vehicle]["loss"] = loss
        self.available.append(vehicle)
