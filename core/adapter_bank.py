"""Shared base + per-context adapters.

The model's state is partitioned (utils.compression_utils.partition_model_indices) into
  base     - the shared backbone, mixed from every upload at `base.mixing_alpha`
  adapter  - LoRA weights + classifier head + normalisation layers, one copy per context,
             mixed at `adapters.mixing_alpha`
A new context's adapter is initialised directly from the uploading vehicle's adapter weights.
Context 0 starts from the model's initial adapter, so its first upload is mixed, not copied.
"""

from typing import Any, Dict, List, Tuple, Union

import numpy as np
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays

from core.aggregation import StrategyFactory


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
    ):
        self.base_idx = list(base_idx)
        self.adapter_idx = list(adapter_idx)
        self.total_len = len(init_arrays)
        self.factory = strategy_factory
        self.adapter_alpha = adapter_alpha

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
        self.adapters[context] = strategy.average(
            self.adapters[context], ndarrays_to_parameters(inc_adapter), staleness, num_examples
        )
        return l1_shift(old, parameters_to_ndarrays(self.adapters[context]))
