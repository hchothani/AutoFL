"""Shared base + per-context adapters.

The model's state is partitioned (utils.compression_utils.partition_model_indices) into
  base     - the shared backbone, mixed from every upload at `base.mixing_alpha`
  adapter  - LoRA weights + classifier head + normalisation layers, one copy per context,
             mixed at `adapters.mixing_alpha`
LoRA pairs in the adapter are mixed per `lora_aggregation` (core/lora_merge.py): element-wise
("factors") or as the low-rank product B@A re-factored to rank r ("product").
A new context's adapter is initialised directly from the uploading vehicle's adapter weights.
Context 0 starts from the model's initial adapter, so its first upload is mixed, not copied.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays

from core.aggregation import StrategyFactory
from core.lora_merge import lora_pairs, mix_lora_product


def l1_shift(old: List[np.ndarray], new: List[np.ndarray]) -> float:
    """L1 norm of the element-wise difference between two weight snapshots."""
    return float(sum(np.sum(np.abs(o - n)) for o, n in zip(old, new)))


class AdapterBank:
    def __init__(
        self,
        init_arrays: List[np.ndarray],
        base_idx: List[int],
        adapter_idx: List[int],
        strategy_factory: StrategyFactory,
        base_alpha: float,
        adapter_alpha: float,
        initial_phase_samples: int,
        lora_aggregation: str = "factors",
        keys: Optional[Sequence[str]] = None,
    ):
        self.base_idx = list(base_idx)
        self.adapter_idx = list(adapter_idx)
        self.total_len = len(init_arrays)
        self.factory = strategy_factory
        self.adapter_alpha = adapter_alpha
        if lora_aggregation not in ("factors", "product"):
            raise ValueError(f"lora_aggregation must be 'factors' or 'product', got '{lora_aggregation}'")
        self.lora_aggregation = lora_aggregation
        self.lora_pairs: List[Tuple[int, int]] = []
        if lora_aggregation == "product":
            if keys is None:
                raise ValueError("lora_aggregation='product' needs the state-dict keys")
            self.lora_pairs = lora_pairs([keys[i] for i in self.adapter_idx])

        init_base, init_adapter = self.split(init_arrays)
        self.base: Parameters = ndarrays_to_parameters(init_base)
        self.base_strategy = strategy_factory(initial_phase_samples, base_alpha)
        self.adapters: Dict[int, Parameters] = {}
        self.adapter_strategies: Dict[int, Any] = {}
        if self.has_adapters:
            self.adapters[0] = ndarrays_to_parameters(init_adapter)
            self.adapter_strategies[0] = strategy_factory(initial_phase_samples, adapter_alpha)

    @property
    def has_adapters(self) -> bool:
        return len(self.adapter_idx) > 0

    def merge(self, drop: int, keep: int) -> None:
        """Context `drop` was merged into `keep`: keep's adapter survives; if only drop has one
        (keep still pending), drop's adapter becomes keep's."""
        if drop in self.adapters and keep not in self.adapters:
            self.adapters[keep] = self.adapters[drop]
            if drop in self.adapter_strategies:
                self.adapter_strategies[keep] = self.adapter_strategies[drop]
        self.adapters.pop(drop, None)
        self.adapter_strategies.pop(drop, None)

    def default_context(self) -> int:
        """Newest adapter (0 when there are none)."""
        return max(self.adapters.keys()) if self.adapters else 0

    def split(self, arrays: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        return [arrays[i] for i in self.base_idx], [arrays[i] for i in self.adapter_idx]

    def combine(self, base: List[np.ndarray], adapter: List[np.ndarray]) -> List[np.ndarray]:
        combined: List[Any] = [None] * self.total_len
        for i, val in zip(self.base_idx, base):
            combined[i] = val
        for i, val in zip(self.adapter_idx, adapter):
            combined[i] = val
        return combined

    def compose(self, context: int) -> Parameters:
        """Full model = shared base + adapter `context` (newest adapter if it does not exist)."""
        if not self.has_adapters:
            return self.base
        adapter = self.adapters.get(context, self.adapters[self.default_context()])
        return ndarrays_to_parameters(
            self.combine(parameters_to_ndarrays(self.base), parameters_to_ndarrays(adapter))
        )

    def update_base(self, inc_base: List[np.ndarray], staleness: float, num_examples: int, phase_samples: int) -> float:
        old = parameters_to_ndarrays(self.base)
        self.base_strategy.total_samples = phase_samples
        self.base = self.base_strategy.average(self.base, ndarrays_to_parameters(inc_base), staleness, num_examples)
        return l1_shift(old, parameters_to_ndarrays(self.base))

    def update_adapter(
        self, context: int, inc_adapter: List[np.ndarray], staleness: float, num_examples: int, phase_samples: int
    ) -> Union[float, str]:
        """Mixes the upload into adapter `context`, or initialises it from the upload if new."""
        if not self.has_adapters:
            return 0.0
        if context not in self.adapters:
            self.adapters[context] = ndarrays_to_parameters(inc_adapter)
            self.adapter_strategies[context] = self.factory(phase_samples, self.adapter_alpha)
            return "INITIALIZED"
        old = parameters_to_ndarrays(self.adapters[context])
        strategy = self.adapter_strategies[context]
        strategy.total_samples = phase_samples
        if self.lora_pairs:
            w = strategy.fedasync_weight(staleness, num_examples)
            self.adapters[context] = ndarrays_to_parameters(mix_lora_product(old, inc_adapter, w, self.lora_pairs))
        else:
            self.adapters[context] = strategy.average(
                self.adapters[context], ndarrays_to_parameters(inc_adapter), staleness, num_examples
            )
        return l1_shift(old, parameters_to_ndarrays(self.adapters[context]))

    # ── synchronous rounds (FedAvg) ────────────────────────────────────────────

    def weighted_mean(self, arrays: List[List[np.ndarray]], weights: List[float],
                      lora_product: bool = False) -> List[np.ndarray]:
        """Weighted mean of several weight lists, as a running mix (m_i = mix(m_{i-1}, x_i,
        w_i / sum_{j<=i} w_j)): exact for element-wise averaging; with lora_product, LoRA pairs
        are mixed as products (re-factored at each step, like the asynchronous path).
        Non-floating arrays (counters) take the last value."""
        pairs = self.lora_pairs if lora_product else []
        out, total = [a.copy() for a in arrays[0]], float(weights[0])
        for x, w in zip(arrays[1:], weights[1:]):
            total += float(w)
            out = mix_lora_product(out, x, float(w) / total if total > 0 else 0.0, pairs)
        return out

    def set_base_mean(self, bases: List[List[np.ndarray]], weights: List[float]) -> float:
        old = parameters_to_ndarrays(self.base)
        self.base = ndarrays_to_parameters(self.weighted_mean(bases, weights))
        return l1_shift(old, parameters_to_ndarrays(self.base))

    def set_adapter_mean(self, context: int, adapters: List[List[np.ndarray]], weights: List[float]) -> None:
        """Adapter `context` = weighted mean of this round's adapters routed to it (created if new)."""
        if not self.has_adapters:
            return
        if context not in self.adapters:
            self.adapter_strategies[context] = self.factory(1, self.adapter_alpha)
        self.adapters[context] = ndarrays_to_parameters(
            self.weighted_mean(adapters, weights, lora_product=bool(self.lora_pairs)))
