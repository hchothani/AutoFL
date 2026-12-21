"""Construction of the asynchronous mixing strategy (FedAsync / AsyncFedED / unweighted).

Each bank component (shared base, each context adapter) owns one strategy instance with its own
mixing rate; staleness and sample-weighting settings come from `aggregation.*`.
"""

from typing import Callable

from algorithms.async_fl import AsynchronousStrategy

StrategyFactory = Callable[[int, float], AsynchronousStrategy]


def make_strategy_factory(agg_cfg, num_vehicles: int) -> StrategyFactory:
    """Returns factory(total_samples, mixing_alpha) -> AsynchronousStrategy."""

    def factory(total_samples: int, mixing_alpha: float) -> AsynchronousStrategy:
        return AsynchronousStrategy(
            total_samples=total_samples,
            staleness_alpha=agg_cfg.staleness.paflm_alpha,
            fedasync_mixing_alpha=mixing_alpha,
            fedasync_a=agg_cfg.staleness.a,
            num_clients=num_vehicles,
            async_aggregation_strategy=agg_cfg.strategy,
            use_staleness=agg_cfg.staleness.enabled,
            use_sample_weighing=agg_cfg.sample_weighting,
        )

    return factory
