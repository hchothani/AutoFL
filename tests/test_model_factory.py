import pytest
import torch.nn as nn

from utils.config import load_config
from utils.model_factory import create_model


def _cfg(model_name, num_classes, in_channels, input_size, lora=False, init="scratch"):
    # scratch by default: the tests must not download pretrained weights
    cfg = load_config(None, None, [f"model.name={model_name}", f"adapters.lora.enabled={str(lora).lower()}",
                                   f"model.init={init}"])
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
    """ResNet with a non-RGB, small input: new 1-channel stem at stride 1, no max-pool."""
    model = create_model(_cfg("resnet18", 43, 1, 28))
    assert isinstance(model, nn.Module)
    assert model.fc.out_features == 43
    assert model.conv1.in_channels == 1 and model.conv1.stride == (1, 1)
    assert isinstance(model.maxpool, nn.Identity)


def test_factory_passes_pretrained_flag(monkeypatch):
    """model.init decides the `pretrained` argument; models without it (SimpleCNN) never get it."""
    import models
    seen = {}

    def fake_resnet18(num_classes=10, in_channels=3, input_size=32, pretrained=False):
        seen["pretrained"] = pretrained
        return nn.Linear(2, num_classes)

    monkeypatch.setattr(models, "get_model_class", lambda name: fake_resnet18)
    import utils.model_factory as mf
    monkeypatch.setattr(mf, "get_model_class", lambda name: fake_resnet18)
    create_model(_cfg("resnet18", 10, 3, 32, init="auto"))
    assert seen["pretrained"] is True
    create_model(_cfg("resnet18", 10, 3, 32, init="scratch"))
    assert seen["pretrained"] is False
