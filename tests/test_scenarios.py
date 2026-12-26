"""Step 7: scenario schedules (recurring contexts), domain-incremental corruptions, class order."""

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset
from torchvision import transforms

import utils.data_loader as dl
from utils.cl_metrics import AccuracyMatrix, context_quality, reuse_rate
from utils.config import ConfigError, load_config, num_true_contexts, scenario_schedule
from utils.run_log import cl_rows
from workloads.corruptions import CORRUPTIONS, CorruptedDataset, corrupt


# ── a tiny fake workload: 10 classes, 3 channels, normalised like a real one ─────────────────────

class FakeImages(Dataset):
    def __init__(self, n, channels=3, size=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.data = torch.rand(n, channels, size, size, generator=g)
        self.targets = [i % 10 for i in range(n)]
        mean, std = [0.5] * channels, [0.25] * channels
        self.transform = transforms.Compose([transforms.Normalize(mean, std)])

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.transform(self.data[i]), self.targets[i]


@pytest.fixture
def fake_workload(monkeypatch):
    def load(name, data_dir):
        return FakeImages(400, seed=1), FakeImages(200, seed=2), {"num_classes": 10, "in_channels": 3, "input_size": 8}
    monkeypatch.setattr(dl, "load_workload", load)


def cfg_with(*overrides):
    return load_config(overrides=["scenario.num_vehicles=2", "client.batch_size=4", *overrides])


def classes_of(loader):
    return sorted({int(y) for _, ys in loader for y in ys})


# ── config ───────────────────────────────────────────────────────────────────────────────────────

def test_default_schedule_is_one_new_context_per_phase():
    cfg = cfg_with()
    assert scenario_schedule(cfg) == [0, 1, 2, 3, 4] and num_true_contexts(cfg) == 5
    assert cfg.scenario.type == "class_il" and cfg.scenario.class_order == "natural"


@pytest.mark.parametrize("bad, msg", [
    (["scenario.schedule=[0,1,2]"], "num_phases"),
    (["scenario.schedule=[0,2,1,0,1]"], "first appear in order"),
    (["scenario.schedule=[1,0,1,0,1]"], "first appear in order"),
    (["scenario.type=domain_il", "scenario.domains=[clear,snow]"], "unknown"),
    (["scenario.type=domain_il", "scenario.domains=[clear,night]"], "one domain per true context"),
    (["scenario.severity=6"], "severity"),
    (["scenario.type=task_il"], "scenario.type"),
    (["scenario.class_order=random"], "class_order"),
])
def test_bad_scenarios_are_rejected(bad, msg):
    with pytest.raises(ConfigError, match=msg):
        cfg_with(*bad)


def test_recurring_schedule_accepted():
    cfg = cfg_with("scenario.schedule=[0,1,2,0,1]")
    assert scenario_schedule(cfg) == [0, 1, 2, 0, 1] and num_true_contexts(cfg) == 3


# ── data ─────────────────────────────────────────────────────────────────────────────────────────

def test_default_class_il_unchanged(fake_workload):
    cfg = cfg_with()
    train, test, glob, _ = dl.get_data_loaders(cfg)
    assert len(glob) == 5 and len(train[0]) == 5
    for p in range(5):
        assert classes_of(glob[p]) == [2 * p, 2 * p + 1]
        assert set(classes_of(train[0][p])) <= {2 * p, 2 * p + 1}


def test_recurring_class_il(fake_workload):
    cfg = cfg_with("scenario.schedule=[0,1,2,0,1]")
    train, _, glob, _ = dl.get_data_loaders(cfg)
    assert len(glob) == 3 and len(train[0]) == 5     # one test set per true context, one loader per phase
    assert classes_of(glob[0]) == [0, 1, 2]          # 3 contexts of 10 classes: 3, 3, 4
    assert set(classes_of(train[0][3])) <= {0, 1, 2}
    # the recurring phase brings other samples of the context than its first visit (iid re-split)
    assert set(map(int, train[0][0].dataset.indices)) != set(map(int, train[0][3].dataset.indices))


def test_shuffled_class_order_is_seeded_and_a_partition(fake_workload):
    a = dl.get_data_loaders(cfg_with("scenario.class_order=shuffled", "seed=1"))[2]
    b = dl.get_data_loaders(cfg_with("scenario.class_order=shuffled", "seed=1"))[2]
    c = dl.get_data_loaders(cfg_with("scenario.class_order=shuffled", "seed=2"))[2]
    ga, gb, gc = ([classes_of(l) for l in g] for g in (a, b, c))
    assert ga == gb and ga != gc
    assert sorted(x for grp in ga for x in grp) == list(range(10))
    assert ga != [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]


def test_domain_il_contexts(fake_workload):
    cfg = cfg_with("scenario.type=domain_il", "scenario.schedule=[0,1,2,0,1]")
    train, _, glob, _ = dl.get_data_loaders(cfg)
    assert len(glob) == 3
    assert [ds.domain for ds in (l.dataset for l in glob)] == ["clear", "night", "fog"]
    assert classes_of(glob[1]) == list(range(10))        # every context holds all classes
    assert train[0][3].dataset.domain == "clear" and train[1][4].dataset.domain == "night"
    # test shards are disjoint across contexts
    idx = [set(l.dataset.dataset.indices.tolist()) for l in glob]
    assert not (idx[0] & idx[1]) and not (idx[1] & idx[2])


# ── corruptions ─────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("domain", sorted(CORRUPTIONS))
@pytest.mark.parametrize("channels", [1, 3])
def test_corruptions_shape_range_and_effect(domain, channels):
    x = torch.rand(channels, 16, 16, generator=torch.Generator().manual_seed(0)) * 0.6 + 0.2
    for s in range(1, 6):
        y = corrupt(x.clone(), domain, s, torch.Generator().manual_seed(1))
        assert y.shape == x.shape and float(y.min()) >= 0.0 and float(y.max()) <= 1.0
        if domain == "clear":
            assert torch.equal(y, x)
        else:
            assert (y - x).abs().mean() > 1e-3


def test_corruption_strength_grows_with_severity():
    x = torch.rand(3, 32, 32, generator=torch.Generator().manual_seed(0))
    for domain in ("night", "fog", "blur"):
        d = [float((corrupt(x, domain, s, torch.Generator().manual_seed(1)) - x).abs().mean()) for s in (1, 3, 5)]
        assert d[0] < d[1] < d[2], domain


def test_corrupted_dataset_is_deterministic_per_image_and_renormalised():
    base = FakeImages(20)
    ds = CorruptedDataset(base, "rain", 3, seed=7)
    x1, y1 = ds[4]
    x2, y2 = ds[4]
    assert torch.equal(x1, x2) and y1 == y2
    assert not torch.equal(ds[4][0], ds[5][0])
    # un-normalised result stays in [0, 1]
    raw = x1 * 0.25 + 0.5
    assert float(raw.min()) >= -1e-6 and float(raw.max()) <= 1 + 1e-6
    assert torch.equal(CorruptedDataset(base, "clear", 3, seed=7)[4][0], base[4][0])
    other_seed = CorruptedDataset(base, "rain", 3, seed=8)[4][0]
    assert not torch.equal(other_seed, x1)


def test_corruption_is_fixed_by_the_original_image_not_the_subset_position():
    base = FakeImages(30)
    a = CorruptedDataset(torch.utils.data.Subset(base, [3, 7, 9]), "night", 4, seed=1)
    b = CorruptedDataset(torch.utils.data.Subset(base, [9, 3]), "night", 4, seed=1)
    assert torch.equal(a[2][0], b[0][0]) and torch.equal(a[0][0], b[1][0])   # same image, same corruption
    c = CorruptedDataset(torch.utils.data.Subset(base, [5, 7]), "night", 4, seed=1)
    assert torch.equal(c[1][0], a[1][0])                                     # image 7 in both
    assert not torch.equal(c[0][0], a[0][0])                                 # first slot, different images


def test_signature_transform_swap_reaches_root_through_corruption():
    from core.signature import root_dataset
    base = FakeImages(10)
    assert root_dataset(CorruptedDataset(torch.utils.data.Subset(base, [1, 2]), "fog", 2, 0)) is base


# ── metrics on a schedule ───────────────────────────────────────────────────────────────────────

def test_accuracy_matrix_recurring_schedule():
    m = AccuracyMatrix([0, 1, 0])
    assert m.num_contexts == 2
    m.record(0, [0.9, 0.1])
    out = m.record(1, [0.5, 0.8])
    assert out["acc"] == pytest.approx(0.65) and out["bwt"] == pytest.approx(-0.4)
    # phase 2 retrains context 0: it is the current context, so BWT/forgetting only judge context 1
    out = m.record(2, [0.95, 0.6])
    assert out["acc"] == pytest.approx(0.775)
    assert out["bwt"] == pytest.approx(0.6 - 0.8) and out["forgetting"] == pytest.approx(0.8 - 0.6)
    assert m.table()[2] == [2, 0.95, 0.6]


def test_accuracy_matrix_bwt_after_recurrence_uses_last_training():
    m = AccuracyMatrix([0, 1, 0, 1])
    for i, row in enumerate([[0.9, 0.0], [0.4, 0.8], [0.85, 0.5], [0.7, 0.9]]):
        out = m.record(i, row)
    # context 0 last trained at phase 2 (0.85): bwt = 0.7 - 0.85; forgetting = max(R[0..2][0]) - 0.7
    assert out["bwt"] == pytest.approx(0.7 - 0.85)
    assert out["forgetting"] == pytest.approx(0.9 - 0.7)


def test_cl_rows_use_true_context_columns():
    mats = {"routed": AccuracyMatrix([0, 1, 0])}
    res = {"routed": (0.0, {"phase_0_accuracy": 0.9, "phase_1_accuracy": 0.2})}
    assert cl_rows(mats, 0, res, "routed")["cl/acc"] == pytest.approx(0.9)


def test_reuse_rate():
    # (phase, true context, context)
    assert reuse_rate([(0, 0, 0), (1, 1, 1)]) is None
    ups = [(0, 0, 0), (0, 0, 0), (1, 1, 1), (2, 0, 0), (2, 0, 2), (3, 1, 1)]
    assert reuse_rate(ups) == pytest.approx(2 / 3)
    # a new context opened in the recurring phase does not count as already holding it later on
    assert reuse_rate([(0, 0, 0), (1, 0, 5), (2, 0, 5)]) == pytest.approx(0.5)


def test_context_quality_scores_true_contexts_not_phases():
    # recurring schedule [0, 1, 0] routed perfectly: counts keyed by true context
    counts = {(0, 0): 20, (1, 1): 10}
    q = context_quality(counts)
    assert q["purity"] == 1.0 and q["per_phase_mean"] == 1.0 and q["nmi"] == pytest.approx(1.0)


def test_run_name_shows_scenario():
    from utils.logger import generate_run_name
    assert "dil" not in generate_run_name(cfg_with()) and "sched" not in generate_run_name(cfg_with())
    name = generate_run_name(cfg_with("scenario.type=domain_il", "scenario.schedule=[0,1,2,0,1]"))
    assert "5ph-dil_sev3-sched01201" in name
    assert "shuf" in generate_run_name(cfg_with("scenario.class_order=shuffled"))


def test_vehicles_without_data_in_a_phase_get_no_loader(fake_workload):
    # niid with a tiny alpha and many vehicles: some vehicles hold none (or one) of a phase's images
    cfg = cfg_with("scenario.split=niid", "scenario.alpha=0.01", "scenario.num_vehicles=20")
    train, test, glob, _ = dl.get_data_loaders(cfg)
    flat = [l for row in train for l in row]
    assert any(l is None for l in flat), "the setting should produce empty vehicles"
    assert all(len(l.dataset) >= 2 for l in flat if l is not None)
    assert all(l is None or len(l.dataset) > 0 for row in test for l in row)
    # every phase still has data somewhere, and the global test sets are untouched
    assert all(any(train[v][p] is not None for v in range(20)) for p in range(5))
    assert len(glob) == 5
