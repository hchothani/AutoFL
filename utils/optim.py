"""Client optimizer construction from client.optimizer config."""

from typing import Any, Dict, Iterable

import torch


def build_optimizer(params: Iterable[torch.nn.Parameter], opt_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    name = str(opt_cfg.get("name", "sgd")).lower()
    if name == "sgd":
        return torch.optim.SGD(
            params,
            lr=float(opt_cfg["lr"]),
            momentum=float(opt_cfg.get("momentum", 0.0)),
            weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
        )
    raise ValueError(f"Unsupported optimizer '{name}'")
