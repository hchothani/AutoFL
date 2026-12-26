"""Step 7b: optional label-aware context identification (context.label_aware).

Synthetic features with class structure: each class has its own centre; a context is a set of
classes (class-IL) or the same classes under a shifted condition (domain-IL). Vehicles differ in
their class mix (non-iid)."""

import numpy as np
import pytest
import torch
import torch.nn as nn
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from core.adapter_bank import AdapterBank
from core.context_bank import ContextBank
from core.signature import (ContextState, SignatureMaker, classcond_t2, mixture_score, pair_t2,
                            t2_statistic)
from core.server import RSUServer
from utils.config import ConfigError, load_config
from utils.logger import generate_run_name
from utils.peft_utils import wrap_with_lora

DIM = 16
CENT = np.random.default_rng(0).normal(size=(6, DIM)) * 2.0
SHIFT = np.random.default_rng(1).normal(size=DIM) * 0.6     # a "condition" moving every class
MAKER = SignatureMaker({"enabled": False})


def vehicle(classes, mix, n=600, seed=0, shift=False):
    """Features and labels of a vehicle holding `classes` in proportions `mix`."""
    rng = np.random.default_rng(seed)
    y = rng.choice(classes, size=n, p=np.asarray(mix) / np.sum(mix))
    X = CENT[y] + rng.normal(size=(n, DIM)) + (SHIFT if shift else 0.0)
    return X, y


def sig(classes, mix, n=600, seed=0, shift=False, labels=True):
    X, y = vehicle(classes, mix, n, seed, shift)
    return MAKER(X, y if labels else None, 5)


# ── statistics ──────────────────────────────────────────────────────────────────────────────────

def test_signature_class_statistics_respect_min_count():
    X, y = vehicle([0, 1], [0.5, 0.5], n=200, seed=1)
    y[:3] = 4                                            # 3 images of class 4: below min_class_count
    s = MAKER(X, y, 5)
    assert set(s.classes) == {0, 1}
    assert s.classes[0].n == (y == 0).sum()
    assert np.allclose(s.classes[1].mu, X[y == 1].mean(0))
    assert MAKER(X).classes is None                      # no labels: label-free signature
    assert s.digest() == MAKER(X, y, 5).digest() and s.digest() != MAKER(X[1:], y[1:], 5).digest()


def test_classcond_ignores_the_class_mix_but_catches_shifts_and_new_classes():
    ctx = ContextState.from_signature(sig([0, 1], [0.5, 0.5], seed=1))
    ctx.merge(sig([0, 1], [0.5, 0.5], seed=2), 0.9)
    ctx.add_classes(sig([0, 1], [0.5, 0.5], seed=2))
    skewed = sig([0, 1], [0.9, 0.1], seed=3)
    assert t2_statistic(skewed, ctx) > 4                 # the pooled rule opens a new context ...
    assert classcond_t2(skewed, ctx) < 4                 # ... the label-aware one does not
    assert classcond_t2(sig([0, 1], [0.1, 0.9], seed=4), ctx) < 4
    assert classcond_t2(sig([0, 1], [0.5, 0.5], seed=5, shift=True), ctx) > 4   # new condition
    assert classcond_t2(sig([2, 3], [0.5, 0.5], seed=6), ctx) == float("inf")    # new classes
    assert classcond_t2(sig([0, 1], [0.5, 0.5], seed=7, labels=False), ctx) == float("inf")


def test_same_data_is_counted_once_in_class_statistics():
    s = sig([0, 1], [0.5, 0.5], seed=1)
    ctx = ContextState.from_signature(s)
    n0 = ctx.classes[0][0]
    ctx.add_classes(s)                                   # a returning vehicle with the same data
    assert ctx.classes[0][0] == n0
    ctx.add_classes(sig([0, 1], [0.5, 0.5], seed=2))
    assert ctx.classes[0][0] > n0


# ── context bank ────────────────────────────────────────────────────────────────────────────────

def _bank(label_aware, merge_every=5):
    return ContextBank(threshold=0.35, ema=0.9, num_phases=4, rule="t2", k=4.0,
                       label_aware=label_aware, merge_every=merge_every)


def test_label_aware_bank_keeps_one_context_per_class_set_under_non_iid_mixes():
    mixes = [[0.9, 0.1], [0.1, 0.9], [0.5, 0.5], [0.7, 0.3], [0.2, 0.8]]
    free, aware = _bank(False), _bank(True)
    for i, mix in enumerate(mixes):
        free.assign_signature(sig([0, 1], mix, seed=10 + i))
        aware.assign_signature(sig([0, 1], mix, seed=10 + i))
    assert len(free) > 1                                 # today's rule over-splits
    assert len(aware) == 1
    # a new class set and a new condition still open contexts
    c_new, _, new1 = aware.assign_signature(sig([2, 3], [0.6, 0.4], seed=30))
    c_shift, _, new2 = aware.assign_signature(sig([0, 1], [0.6, 0.4], seed=31, shift=True))
    assert new1 and new2 and len({0, c_new, c_shift}) == 3


def test_label_free_default_is_unchanged_by_class_statistics():
    a, b = _bank(False), _bank(False)
    for i, mix in enumerate([[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]]):
        ra = a.assign_signature(sig([0, 1], mix, seed=i))
        rb = b.assign_signature(sig([0, 1], mix, seed=i, labels=False))
        assert ra == rb


def test_consolidation_merges_contexts_linked_by_a_shared_class_and_never_others():
    bank = _bank(True, merge_every=1)
    c_cat, _, _ = bank.assign_signature(sig([0], [1.0], seed=1))
    bank.record(c_cat, 0, None, True)
    c_dog, _, new = bank.assign_signature(sig([1], [1.0], seed=2))
    bank.record(c_dog, 0, None, True)
    assert new and len(bank) == 2                        # no shared class yet: two contexts
    c_other, _, _ = bank.assign_signature(sig([2, 3], [0.5, 0.5], seed=3))
    bank.record(c_other, 1, None, True)
    c_both, _, _ = bank.assign_signature(sig([0, 1], [0.5, 0.5], seed=4))   # links cat and dog
    assert len(bank) == 2                                 # {cat, dog} merged; {2, 3} untouched
    assert bank.resolve(c_cat) == bank.resolve(c_dog) == bank.resolve(c_both)
    assert bank.resolve(c_other) == c_other
    assert bank.merge_log and all(k in bank.states for _, k in bank.merge_log)
    # bookkeeping follows the merge: phase 0's uploads all sit in the survivor
    keep = bank.resolve(c_cat)
    assert bank.phase_to_context[0] == {keep}
    assert bank.assignment_counts[(keep, 0)] == 2
    # the same classes under another condition never merge into it
    c_shift, _, _ = bank.assign_signature(sig([0, 1], [0.5, 0.5], seed=5, shift=True))
    assert bank.resolve(c_shift) != keep and len(bank) == 3


def test_pair_t2_matches_same_context_and_rejects_shift():
    a = ContextState.from_signature(sig([0, 1], [0.8, 0.2], seed=1))
    b = ContextState.from_signature(sig([0, 1], [0.2, 0.8], seed=2))
    c = ContextState.from_signature(sig([0, 1], [0.5, 0.5], seed=3, shift=True))
    assert pair_t2(a, b) < 4 and pair_t2(a, c) > 4
    assert pair_t2(a, ContextState.from_signature(sig([2], [1.0], seed=4))) == float("inf")


def test_mixture_routing_of_unlabeled_test_vehicles():
    # contexts built from skewed vehicles; a balanced, unlabeled test vehicle of context A
    A = ContextState.from_signature(sig([0, 1], [0.95, 0.05], seed=1))
    A.add_classes(sig([0, 1], [0.05, 0.95], seed=2))
    B = ContextState.from_signature(sig([2, 3], [0.5, 0.5], seed=3))
    test = sig([0, 1], [0.5, 0.5], n=200, seed=9, labels=False)
    assert mixture_score(test, A) < 0.1 and mixture_score(test, B) > 10 * mixture_score(test, A)
    shifted = sig([0, 1], [0.5, 0.5], n=200, seed=9, labels=False, shift=True)
    assert mixture_score(shifted, A) > mixture_score(test, A)
    assert mixture_score(test, ContextState.from_signature(sig([0], [1.0], seed=1, labels=False))) == float("inf")


# ── RSU: adapters follow merges ─────────────────────────────────────────────────────────────────

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Linear(DIM, 8)
        self.fc = nn.Linear(8, 6)

    def forward(self, x):
        return self.fc(torch.relu(self.f(x)))


def _server(merge_every=1):
    cfg = load_config(None, None, ["scenario.num_phases=2", "scenario.num_vehicles=4",
                                   "context.label_aware.enabled=true",
                                   f"context.label_aware.merge_every={merge_every}"])
    torch.manual_seed(0)
    return RSUServer(cfg, wrap_with_lora(Tiny(), cfg), 4, [1000, 1000], verbose=False)


def _upload(server, vehicle, shift):
    arrays = [a + shift if np.issubdtype(a.dtype, np.floating) else a
              for a in parameters_to_ndarrays(server.adapters.compose(0))]
    res = FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                 num_examples=250, metrics={"loss": 1.0})
    return server.handle_update(vehicle, res, 0, staleness=1.0)


def test_server_merges_keep_the_larger_adapter_and_follow_in_flight_jobs():
    server = _server()
    _, c_cat = server.dispatch(0, sig([0], [1.0], n=2000, seed=1))   # the larger context
    _upload(server, 0, 0.1)                                    # context 0 gets an adapter
    _, c_dog = server.dispatch(1, sig([1], [1.0], seed=2))     # pending, in flight
    assert c_dog != c_cat and server.warm_start.get(c_dog) == c_cat
    kept = parameters_to_ndarrays(server.adapters.adapters[c_cat])
    _, c_both = server.dispatch(2, sig([0, 1], [0.5, 0.5], seed=3))   # links them -> merge
    assert server.contexts.resolve(c_dog) == c_cat == c_both
    assert set(server.adapters.adapters) == {c_cat}            # larger context's adapter survives
    assert all(np.array_equal(a, b) for a, b in zip(kept, parameters_to_ndarrays(server.adapters.adapters[c_cat])))
    assert server.in_flight[1][0] == c_cat                     # the pending job now updates the survivor
    assert c_dog not in server.warm_start
    assert _upload(server, 1, 0.2) == c_cat
    snap = server.snapshot()
    assert snap.label_aware and set(snap.states) == {c_cat}


def test_adapter_bank_merge_moves_the_adapter_when_the_survivor_is_pending():
    bank = AdapterBank(init_arrays=[np.zeros(2), np.ones(2)], base_idx=[0], adapter_idx=[1],
                       strategy_factory=lambda n, a: object(), base_alpha=0.1, adapter_alpha=0.9,
                       initial_phase_samples=10)
    bank.adapters[3] = ndarrays_to_parameters([np.full(2, 3.0)])
    bank.merge(drop=3, keep=5)                                 # 5 has no adapter yet
    assert 3 not in bank.adapters and np.allclose(parameters_to_ndarrays(bank.adapters[5])[0], 3.0)
    bank.adapters[6] = ndarrays_to_parameters([np.full(2, 6.0)])
    bank.merge(drop=6, keep=5)                                 # both have one: 5's survives
    assert 6 not in bank.adapters and np.allclose(parameters_to_ndarrays(bank.adapters[5])[0], 3.0)


# ── config, run name, system model ──────────────────────────────────────────────────────────────

def test_label_aware_is_off_by_default_and_flaggable():
    cfg = load_config()
    assert cfg.context.label_aware.enabled is False
    assert "labelaware" not in generate_run_name(cfg)
    on = load_config(None, None, None, ["label_aware"])
    assert on.context.label_aware.enabled and "labelaware" in generate_run_name(on)
    for bad in (["context.rule=cosine"], ["context.enabled=false"], ["context.signature=trained"],
                ["context.label_aware.min_class_count=1"], ["mode=sync"]):
        with pytest.raises(ConfigError, match="label_aware"):
            load_config(None, None, ["context.label_aware.enabled=true", *bad])


def test_system_model_charges_class_statistics():
    from core.sim_clock import CostProfile, SystemModel
    cfg = load_config()
    prof = CostProfile(train_s=1e-3, forward_s=1e-4, signature_s=1e-4, device="cpu", key="k")
    sm = SystemModel(cfg.system, prof, 2, 0, local_epochs=1, batch_size=32, recal_batches=1,
                     bn_recalibration=True, bytes_down=1000, bytes_up=1000, signature_bytes=100)
    plain, extra = sm.job(0, 0, 100), sm.job(0, 0, 100, extra_signature_bytes=5000)
    assert extra.bytes_up == plain.bytes_up + 5000 and extra.signature_s > plain.signature_s
