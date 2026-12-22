"""BatchNorm re-estimation (client.bn_recalibration) on vehicles and test vehicles."""

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from core.training import recalibrate_bn
from utils.evaluation import BankSnapshot, Evaluator


def _net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(), nn.Dropout(0.5),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))


def test_recalibration_gives_exact_data_statistics_and_restores_state():
    net = _net().eval()
    bn = net[1]
    bn.running_mean.fill_(50.0)
    bn.running_var.fill_(9.0)
    x = torch.randn(64, 3, 8, 8) * 3 + 1
    used = recalibrate_bn(net, x.split(16), torch.device("cpu"))
    assert used == 4
    with torch.no_grad():
        h = net[0](x)
    assert torch.allclose(bn.running_mean, h.mean(dim=(0, 2, 3)), atol=1e-5)
    # cumulative average of the per-batch unbiased variances
    per_batch = torch.stack([net[0](c).detach().var(dim=(0, 2, 3), unbiased=True) for c in x.split(16)]).mean(0)
    assert torch.allclose(bn.running_var, per_batch, atol=1e-4)
    assert bn.momentum == 0.1 and not net.training and not net[3].training


def test_recalibration_without_batchnorm_or_data_changes_nothing():
    lin = nn.Linear(3, 2)
    assert recalibrate_bn(lin, [torch.randn(4, 3)], torch.device("cpu")) == 0
    net = _net()
    before = net[1].running_mean.clone()
    assert recalibrate_bn(net, [], torch.device("cpu")) == 0
    assert torch.equal(net[1].running_mean, before) and net[1].momentum == 0.1


def test_recalibration_respects_max_batches_and_train_mode():
    net = _net().train()
    loader = DataLoader(TensorDataset(torch.randn(80, 3, 8, 8), torch.zeros(80, dtype=torch.long)), batch_size=16)
    assert recalibrate_bn(net, loader, torch.device("cpu"), max_batches=2) == 2
    assert net.training and net[1].num_batches_tracked.item() == 2


def _snapshot(model):
    arrays = [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]
    return BankSnapshot(base=arrays, adapters={}, prototypes={}, phase_to_context={0: {0}},
                        base_idx=list(range(len(arrays))), lora_idx=[], total_len=len(arrays))


@pytest.mark.parametrize("mode", ["oracle", "prototype"])
def test_test_vehicles_recalibrate_on_their_own_chunk(mode):
    """Aggregated running stats that do not match the data break the eval-mode model; with
    arrival recalibration every test vehicle normalises with its own chunk's statistics."""
    torch.manual_seed(1)
    n = 400
    y = torch.randint(0, 2, (n,))
    x = torch.randn(n, 3, 8, 8) + 4.0 * (2 * y.float() - 1)[:, None, None, None] + 20.0
    net = nn.Sequential(nn.Conv2d(3, 4, 1, bias=False), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1),
                        nn.Flatten(), nn.Linear(4, 2))
    with torch.no_grad():
        net[0].weight.fill_(1.0)
        net[4].weight.copy_(torch.tensor([[-1.0] * 4, [1.0] * 4]))
        net[4].bias.zero_()
        net[1].running_mean.fill_(-500.0)  # wrong statistics: everything looks like class 1
        net[1].running_var.fill_(1.0)
    loader = DataLoader(TensorDataset(x, y), batch_size=64)
    cfg = {"routing": mode, "primary": mode, "vehicle_size": 100, "batch_size": 64, "seed": 0}
    snap = _snapshot(net)
    off = Evaluator(net, [loader], torch.device("cpu"), cfg, bn_recalibration="off").evaluate(snap)[mode][1]
    on = Evaluator(net, [loader], torch.device("cpu"), cfg, bn_recalibration="arrival").evaluate(snap)[mode][1]
    assert off["accuracy"] == pytest.approx(float((y == 1).float().mean()))
    assert on["accuracy"] > 0.95
    # the evaluator leaves the model as it found it
    assert net[1].running_mean[0].item() == -500.0
