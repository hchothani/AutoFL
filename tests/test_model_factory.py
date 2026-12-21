import pytest
import torch.nn as nn

from utils.config import load_config
from utils.model_factory import create_model


def _cfg(model_name, num_classes, in_channels, input_size, lora=False):
    cfg = load_config(None, None, [f"model.name={model_name}", f"adapters.lora.enabled={str(lora).lower()}"])
    cfg.runtime.num_classes = num_classes
    cfg.runtime.in_channels = in_channels
    cfg.runtime.input_size = input_size
    return cfg


def test_factory_requires_runtime_metadata():
    """Models can only be built after the workload has filled cfg.runtime."""
    cfg = load_config(None, None, [])
    with pytest.raises(RuntimeError, match="runtime"):
        create_model(cfg)


def test_factory_builds_simple_cnn():
    """SimpleCNN requires 'input_size'. The factory should provide it."""
    model = create_model(_cfg("simple_cnn", 10, 3, 32))
    assert isinstance(model, nn.Module)
    assert hasattr(model, "feature_size")


def test_factory_builds_resnet_safely():
    """ResNet does NOT accept 'input_size'; the factory's signature inspection must drop it."""
    model = create_model(_cfg("resnet18", 43, 1, 28))
    assert isinstance(model, nn.Module)
    assert model.fc.out_features == 43
    assert model.conv1[0].in_channels == 1
