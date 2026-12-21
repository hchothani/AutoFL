"""Workload registry. Dataset modules are imported lazily, only when a workload is loaded."""

import importlib

SUPPORTED_WORKLOADS = ("cifar10", "cifar100", "gtsrb", "mnist", "eurosat", "svhn")
_WORKLOAD_REGISTRY = {name: name for name in SUPPORTED_WORKLOADS}  # name -> module in workloads/


def load_workload(workload_name: str, data_dir: str):
    """Dynamically routes to the correct dataset implementation."""
    if workload_name not in _WORKLOAD_REGISTRY:
        raise ValueError(f"Workload '{workload_name}' not found. Supported: {', '.join(SUPPORTED_WORKLOADS)}")
    module = importlib.import_module(f"workloads.{_WORKLOAD_REGISTRY[workload_name]}")
    return module.get_datasets(data_dir)
