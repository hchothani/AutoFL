"""
core/  —  the AutoFL method, one component per module.

    training.py       local vehicle training + data-signature (prototype) computation
    context_bank.py   context identification: prototype bank, threshold, EMA, routing
    adapter_bank.py   shared base + per-context adapters and their mixing
    aggregation.py    FedAsync / AsyncFedED strategy construction (mixing, staleness, sample weights)
    scheduler.py      which vehicle the RSU serves next
    server.py         RSUServer: composes the above; what the RSU does per upload / dispatch

algorithms/ holds generic FL aggregation and (later) SOTA baselines; runners/ orchestrate
(Ray pool, clocks, phases, evaluation cadence) and never contain method logic.
"""
