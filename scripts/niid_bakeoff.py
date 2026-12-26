"""Step 7b bake-off: which context rule stops non-iid over-splitting without merging true contexts?

Signatures come only from the frozen context encoder, so the RSU's online assignment can be replayed
without training. Encoder features are computed once per image (and per condition for domain-IL),
cached, then every setting re-partitions them exactly as the runs do (utils/data_loader.py).

Rules (the RSU sees one arriving signature at a time; nearest context first)
  C0 t2         today: new context if t^2 > k (core/context_bank.py, the real ContextBank)
  C1 effect     t^2 > k AND effect size D > delta: D = mean_d (mu_v - mu_c)^2 / pooled var_d, the
                distance in standard deviations, independent of sample count. t^2 asks "is this
                difference real?", D "is it large?"; a different class mix of the same context
                is a real but small difference
  C2 hull       t^2 of the residual after explaining the vehicle's mean by the best convex mix of
                the context's member signatures (a different class mix of the same classes lies
                inside the hull of earlier mixes; new classes or a new condition lie outside)
  C3 coverage   the vehicle sends K sub-cluster centroids (k-means on its features) with weights;
                statistic = weighted mean over its centroids of the effect size to the nearest
                component of the context; new context if > delta (proportion-free by design)
  C4 merge      C0 assignment + consolidation every 5 arrivals: two contexts merge if the effect
                size between their pooled means is < delta (keep the larger)
  C5 classcond  class-conditional signatures: the vehicle (which has labels: it trains supervised)
                sends per-class feature mean/var for each class it holds (>= 5 images). Statistic
                = t^2 per class on the classes shared with the context, averaged (weighted by the
                vehicle's counts); no shared class = novel. A different class mix of the same
                context is invisible; new classes share nothing; a new condition shifts every
                class. "+merge": every 5 arrivals, two contexts sharing classes whose per-class
                t^2 <= k merge (joins e.g. a cats-only and a dogs-only context once a vehicle with
                both arrives). Test vehicles (unlabeled) are routed by the pooled t^2, as today.
  C5r reweight  C5 with the context's class means mixed in the vehicle's proportions (one pooled
                t^2), and test vehicles routed by the best mixture of each context's class means.
  LA framework  C5r +merge through the framework's own code (ContextBank, context.label_aware):
                must reproduce the C5r +merge rows.

Per setting x rule: contexts per true context (frag), purity, cross-merged uploads (uploads in a
context whose majority true context is another: harmful), reuse of recurring contexts, routing
accuracy of balanced test vehicles (200 samples, nearest context by the same statistic).

Usage: python scripts/niid_bakeoff.py [--workloads cifar10,gtsrb] [--quick]
Output: results/niid_bakeoff/rows.csv and summary.md
"""

import argparse
import dataclasses
import csv
import itertools
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.context_bank import ContextBank  # noqa: E402
from core.signature import ContextEncoder, Signature, SignatureMaker  # noqa: E402
from utils.config import load_config, scenario_schedule, to_plain_dict  # noqa: E402
from utils.data_loader import get_data_loaders  # noqa: E402
from utils.seeding import derive_seed  # noqa: E402
from workloads import load_workload  # noqa: E402
from workloads.corruptions import CorruptedDataset, root_index  # noqa: E402

CACHE = Path(".cache/bakeoff_features")
LABELS = {}
ONLY = ""
OUT = Path("results/niid_bakeoff")
ROUNDS = {5: 12, 20: 3}          # arrivals per vehicle per phase (~ a 900 s run)
SEVERITY = 3                     # domain-IL: the milder default makes cross-context merges likelier
DOMAINS = ["clear", "night", "fog", "rain", "blur"]
K_SUB = 8


# ── features: one 84-d projected vector per image (per condition for domain-IL) ──────────────────

def projected_features(workload, ctx_k, split, cfg, encoder, maker, device):
    """Z (n_images x 84) of the train or test set, clean (ctx_k None) or under domain ctx_k."""
    tag = "clean" if ctx_k is None else f"{DOMAINS[ctx_k]}{SEVERITY}"
    path = CACHE / f"{workload}_{split}_{tag}_s{cfg.seed}.npy"
    if path.exists():
        return np.load(path)
    train, test, _ = load_workload(workload, cfg.scenario.data_dir)
    # features of the ORIGINAL dataset (indexed like root_index), un-augmented as signatures are;
    # EuroSAT's train/test are Subsets of one base dataset
    from core.signature import root_dataset
    clean_tf = root_dataset(test).transform
    ds = root_dataset(test if split == "test" else train)
    ds.transform = clean_tf
    if ctx_k is not None:
        ds = CorruptedDataset(ds, DOMAINS[ctx_k], SEVERITY, derive_seed(int(cfg.seed), 7100, ctx_k))
    loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False, num_workers=8)
    X = encoder.features(loader, device)
    Z = (X @ maker.W.T).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, Z)
    return Z


def sig_from(Z):
    Z = Z.astype(np.float64)
    return Signature(n=len(Z), mu=Z.mean(0), var=Z.var(0), proto=Z.mean(0))


def kmeans(Z, k, seed):
    rng = np.random.default_rng(seed)
    k = min(k, len(Z))
    C = Z[rng.choice(len(Z), k, replace=False)].astype(np.float64)
    for _ in range(15):
        lab = np.argmin(((Z[:, None, :] - C[None]) ** 2).sum(-1), 1)
        for j in range(k):
            if np.any(lab == j):
                C[j] = Z[lab == j].mean(0)
    w = np.bincount(lab, minlength=k) / len(Z)
    return C[w > 0], w[w > 0]


# ── rules ────────────────────────────────────────────────────────────────────────────────────────

class Ctx:
    def __init__(self, sig, key, atoms=None):
        self.n, self.s1, self.s2 = float(sig.n), sig.mu * sig.n, (sig.var + sig.mu ** 2) * sig.n
        self.members = {key: sig}
        self.atoms = list(atoms) if atoms is not None else []

    def mean(self):
        return self.s1 / self.n

    def var(self):
        return np.maximum(self.s2 / self.n - self.mean() ** 2, 0.0)

    def add(self, sig, key, atoms=None):
        self.n += sig.n
        self.s1 = self.s1 + sig.mu * sig.n
        self.s2 = self.s2 + (sig.var + sig.mu ** 2) * sig.n
        self.members.setdefault(key, sig)
        if atoms is not None:
            self.atoms.extend(atoms)
            if len(self.atoms) > 256:
                self.atoms = self.atoms[-256:]

    def absorb(self, other):
        self.n += other.n
        self.s1 = self.s1 + other.s1
        self.s2 = self.s2 + other.s2
        self.members.update(other.members)
        self.atoms = (self.atoms + other.atoms)[-256:]


def class_stats(Z, y, min_n=5):
    """{class: Signature} of a vehicle's features, classes with at least min_n images."""
    out = {}
    for c in np.unique(y):
        Zc = Z[y == c].astype(np.float64)
        if len(Zc) >= min_n:
            out[int(c)] = sig_from(Zc)
    return out


class CCRule:
    """C5: class-conditional context assignment (optionally with consolidation)."""

    def __init__(self, k=4.0, merge=False, reweight=False):
        self.k, self.merge, self.reweight = k, merge, reweight
        self.ctx, self.cc, self.seen, self.next, self.arrivals, self.alias = {}, {}, {}, 0, 0, {}

    @staticmethod
    def _t2(a, b):                        # a, b: [n, s1, s2] per-class sufficient statistics
        ma, mb = a[1] / a[0], b[1] / b[0]
        va = np.maximum(a[2] / a[0] - ma ** 2, 0)
        vb = np.maximum(b[2] / b[0] - mb ** 2, 0)
        pv = (va * a[0] + vb * b[0]) / (a[0] + b[0]) + 1e-12
        return float(np.mean((ma - mb) ** 2 / (pv * (1 / a[0] + 1 / b[0]))))

    def stat(self, cc, cid):
        shared = [c for c in cc if c in self.cc[cid]]
        if not shared:
            return np.inf
        if self.reweight:
            return self._t2_reweighted(cc, self.cc[cid], shared)
        w = np.array([cc[c].n for c in shared], dtype=float)
        t = [self._t2([cc[c].n, cc[c].mu * cc[c].n, (cc[c].var + cc[c].mu ** 2) * cc[c].n], self.cc[cid][c])
             for c in shared]
        return float(np.dot(w, t) / w.sum())

    @staticmethod
    def _t2_reweighted(cc, ctx_cc, shared):
        """Pooled t^2 between the vehicle's mean (over the shared classes) and the context's
        class means mixed in the VEHICLE's class proportions: the class mix cancels, a shift of
        the condition adds up over every class (full power, unlike averaging per-class tests)."""
        n = np.array([cc[c].n for c in shared], dtype=float)
        p = n / n.sum()
        mu_v = sum(pc * cc[c].mu for pc, c in zip(p, shared))
        mu_k = sum(pc * ctx_cc[c][1] / ctx_cc[c][0] for pc, c in zip(p, shared))
        # within-class variance, pooled over the shared classes of both sides
        wv = sum(pc * cc[c].var for pc, c in zip(p, shared))
        wk = sum(pc * np.maximum(ctx_cc[c][2] / ctx_cc[c][0] - (ctx_cc[c][1] / ctx_cc[c][0]) ** 2, 0)
                 for pc, c in zip(p, shared))
        var = (wv + wk) / 2 + 1e-12
        se = 1.0 / n.sum() + sum(pc ** 2 / ctx_cc[c][0] for pc, c in zip(p, shared))
        return float(np.mean((mu_v - mu_k) ** 2 / (var * se)))

    def _add_cc(self, cid, cc, key):
        if key in self.seen.get(cid, set()):      # the same (vehicle, phase) data: count it once
            return
        self.seen.setdefault(cid, set()).add(key)
        for c, s in cc.items():
            st = self.cc[cid].setdefault(c, [0.0, 0.0, 0.0])
            st[0] += s.n
            st[1] = st[1] + s.mu * s.n
            st[2] = st[2] + (s.var + s.mu ** 2) * s.n

    def assign(self, sig, key, cc):
        self.arrivals += 1
        scored = [(self.stat(cc, cid), cid) for cid in self.ctx] if cc else []
        best = min(scored) if scored else None
        if best is None or best[0] > self.k:
            cid = self.next
            self.next += 1
            self.ctx[cid] = Ctx(sig, key)
            self.cc[cid] = {}
        else:
            cid = best[1]
            self.ctx[cid].add(sig, key)
        self._add_cc(cid, cc, key)
        if self.merge and self.arrivals % 5 == 0:
            self.consolidate()
        return cid

    def consolidate(self):
        merged = True
        while merged and len(self.ctx) > 1:
            merged = False
            for a, b in itertools.combinations(sorted(self.ctx), 2):
                shared = [c for c in self.cc[a] if c in self.cc[b]]
                if not shared:
                    continue
                if self.reweight:
                    small, big = (a, b) if self.ctx[a].n <= self.ctx[b].n else (b, a)
                    as_sig = {c: Signature(n=self.cc[small][c][0], mu=self.cc[small][c][1] / self.cc[small][c][0],
                                           var=np.maximum(self.cc[small][c][2] / self.cc[small][c][0]
                                                          - (self.cc[small][c][1] / self.cc[small][c][0]) ** 2, 0),
                                           proto=None) for c in shared}
                    t = self._t2_reweighted(as_sig, self.cc[big], shared)
                else:
                    w = np.array([min(self.cc[a][c][0], self.cc[b][c][0]) for c in shared])
                    t = np.dot(w, [self._t2(self.cc[a][c], self.cc[b][c]) for c in shared]) / w.sum()
                if t <= self.k:
                    keep, drop = (a, b) if self.ctx[a].n >= self.ctx[b].n else (b, a)
                    self.ctx[keep].absorb(self.ctx.pop(drop))
                    for c, st in self.cc.pop(drop).items():
                        k_st = self.cc[keep].setdefault(c, [0.0, 0.0, 0.0])
                        for i in range(3):
                            k_st[i] = k_st[i] + st[i]
                    self.seen.setdefault(keep, set()).update(self.seen.pop(drop, set()))
                    self.alias[drop] = keep
                    merged = True
                    break

    def resolve(self, cid):
        while cid in self.alias:
            cid = self.alias[cid]
        return cid

    def route(self, sig, atoms=None):
        """Unlabeled test vehicle. Plain: pooled t^2, nearest. Reweight: the context whose class
        means, mixed in the best proportions (simplex fit), explain the vehicle's mean best."""
        if not self.ctx:
            return None
        if not self.reweight:
            return min((t2(sig, c), cid) for cid, c in self.ctx.items())[1]
        best = None
        for cid, c in self.ctx.items():
            classes = [k for k, st in self.cc[cid].items() if st[0] >= 5]
            if not classes:
                continue
            A = np.stack([self.cc[cid][k][1] / self.cc[cid][k][0] for k in classes])
            fit = simplex_fit(sig.mu, A, 1.0 / (sig.var + 1e-12))
            score = float(np.mean((sig.mu - fit) ** 2 / (sig.var + 1e-12)))
            if best is None or score < best[0]:
                best = (score, cid)
        return best[1] if best else min((t2(sig, c), cid) for cid, c in self.ctx.items())[1]


def pooled(sig, c):
    return (c.var() * c.n + sig.var * sig.n) / (c.n + sig.n) + 1e-12


def t2(sig, c, mu_c=None):
    mu_c = c.mean() if mu_c is None else mu_c
    return float(np.mean((sig.mu - mu_c) ** 2 / (pooled(sig, c) * (1.0 / sig.n + 1.0 / c.n))))


def effect(sig, c):
    return float(np.mean((sig.mu - c.mean()) ** 2 / pooled(sig, c)))


def simplex_fit(target, A, w_dim, iters=200):
    """argmin_w sum_d w_dim_d (target_d - (w @ A)_d)^2, w on the simplex (projected gradient)."""
    m = len(A)
    if m == 1:
        return A[0]
    w = np.full(m, 1.0 / m)
    G = (A * w_dim) @ A.T
    b = (A * w_dim) @ target
    step = 1.0 / (np.linalg.norm(G, 2) + 1e-12)
    for _ in range(iters):
        w = w - step * (G @ w - b)
        u = np.sort(w)[::-1]                    # projection onto the simplex
        css = np.cumsum(u) - 1
        r = np.nonzero(u - css / (np.arange(m) + 1) > 0)[0][-1]
        w = np.maximum(w - css[r] / (r + 1), 0)
    return w @ A


def hull_t2(sig, c):
    A = np.stack([s.mu for s in c.members.values()])
    p = pooled(sig, c)
    return t2(sig, c, simplex_fit(sig.mu, A, 1.0 / p))


def coverage(sig_atoms, c):
    cents, w = sig_atoms
    comps = np.stack([a for a in c.atoms])
    v = c.var() + 1e-12
    d = (((cents[:, None, :] - comps[None]) ** 2) / v).mean(-1).min(1)
    return float((w * d).sum())


class Rule:
    """Online context assignment by one rule; contexts are Ctx objects keyed by id."""

    def __init__(self, kind, param):
        self.kind, self.param = kind, param
        self.ctx, self.next = {}, 0
        self.arrivals = 0
        self.alias = {}                         # merged id -> surviving id

    def stat(self, sig, c, atoms=None):
        if self.kind in ("t2", "merge"):
            return t2(sig, c)
        if self.kind == "effect":
            return t2(sig, c), effect(sig, c)
        if self.kind == "hull":
            return hull_t2(sig, c)
        if self.kind == "coverage":
            return coverage(atoms, c)

    def novel(self, s):
        if self.kind == "effect":
            return s[0] > 4.0 and s[1] > self.param
        if self.kind == "coverage":
            return s > self.param
        return s > 4.0

    def score(self, s):
        return s[1] if self.kind == "effect" else s

    def nearest(self, sig, atoms=None):
        best = None
        for cid, c in self.ctx.items():
            st = self.stat(sig, c, atoms)
            if best is None or self.score(st) < best[0]:
                best = (self.score(st), cid, st)
        return best

    def assign(self, sig, key, atoms=None):
        self.arrivals += 1
        near = self.nearest(sig, atoms)
        if near is None or self.novel(near[2]):
            cid = self.next
            self.next += 1
            self.ctx[cid] = Ctx(sig, key, atoms[0] if atoms is not None else None)
        else:
            cid = near[1]
            self.ctx[cid].add(sig, key, atoms[0] if atoms is not None else None)
        if self.kind == "merge" and self.arrivals % 5 == 0:
            self.consolidate()
        return cid

    def consolidate(self):
        merged = True
        while merged and len(self.ctx) > 1:
            merged = False
            for a, b in itertools.combinations(sorted(self.ctx), 2):
                A, B = self.ctx[a], self.ctx[b]
                v = (A.var() * A.n + B.var() * B.n) / (A.n + B.n) + 1e-12
                if np.mean((A.mean() - B.mean()) ** 2 / v) < self.param:
                    keep, drop = (a, b) if A.n >= B.n else (b, a)
                    self.ctx[keep].absorb(self.ctx.pop(drop))
                    self.alias[drop] = keep
                    merged = True
                    break

    def resolve(self, cid):
        while cid in self.alias:
            cid = self.alias[cid]
        return cid

    def route(self, sig, atoms=None):
        near = self.nearest(sig, atoms)
        return None if near is None else near[1]


class BankRule(Rule):
    """C0 through the real ContextBank (t^2, k = 4), so the baseline is exactly today's code."""

    def __init__(self):
        super().__init__("t2_bank", 4.0)
        self.bank = ContextBank(threshold=0.35, ema=0.9, num_phases=1, rule="t2", k=4.0)

    def assign(self, sig, key, atoms=None):
        return self.bank.assign_signature(sig)[0]

    def route(self, sig, atoms=None):
        r = self.bank.ranked(sig)
        return r[0][0] if r else None

    @property
    def n_contexts(self):
        return len(self.bank)


class LabelAwareBankRule:
    """C5r +merge through the framework's own code (ContextBank with context.label_aware and the
    evaluator's mixture routing): must reproduce the C5r +merge rows."""

    def __init__(self):
        self.bank = ContextBank(threshold=0.35, ema=0.9, num_phases=1, rule="t2", k=4.0,
                                label_aware=True, merge_every=5)

    def assign(self, sig, key, cc):
        return self.bank.assign_signature(dataclasses.replace(sig, classes=cc or None))[0]

    def resolve(self, cid):
        return self.bank.resolve(cid)

    def route(self, sig, atoms=None):
        from core.signature import mixture_score
        scores = [(mixture_score(sig, st), c) for c, st in self.bank.states.items()]
        scores = [sc for sc in scores if np.isfinite(sc[0])]
        return min(scores)[1] if scores else None

    @property
    def n_contexts(self):
        return len(self.bank)


RULES = [("C0 t2 k4", lambda: BankRule(), False)]
RULES += [(f"C1 effect d{d:g}", (lambda d=d: Rule("effect", d)), False) for d in (0.02, 0.05, 0.1, 0.2, 0.4)]
RULES += [("C2 hull k4", lambda: Rule("hull", 4.0), False)]
RULES += [(f"C3 coverage d{d:g}", (lambda d=d: Rule("coverage", d)), True) for d in (0.1, 0.2, 0.4, 0.8)]
RULES += [(f"C4 merge d{d:g}", (lambda d=d: Rule("merge", d)), False) for d in (0.02, 0.05, 0.1, 0.2)]
RULES += [("C5 classcond k4", lambda: CCRule(4.0, merge=False), "cc"),
          ("C5 classcond k4 +merge", lambda: CCRule(4.0, merge=True), "cc"),
          ("C5r reweighted k4", lambda: CCRule(4.0, merge=False, reweight=True), "cc"),
          ("C5r reweighted k4 +merge", lambda: CCRule(4.0, merge=True, reweight=True), "cc"),
          ("LA framework", lambda: LabelAwareBankRule(), "cc")]


# ── one setting ─────────────────────────────────────────────────────────────────────────────────

def subset_roots(ds):
    while isinstance(ds, CorruptedDataset):
        ds = ds.dataset
    return np.array([root_index(ds, i) for i in range(len(ds))])


def run_setting(workload, typ, split, alpha, nv, sched, feats, seed=42):
    over = [f"scenario.workload={workload}", f"scenario.type={typ}", f"scenario.split={split}",
            f"scenario.alpha={alpha}", f"scenario.num_vehicles={nv}", f"seed={seed}",
            f"scenario.schedule=[{','.join(map(str, sched))}]", f"scenario.severity={SEVERITY}"]
    cfg = load_config(overrides=over)
    train_loaders, _, global_test, _ = get_data_loaders(cfg)
    sched = scenario_schedule(cfg)
    ctx_feat = (lambda k, split_: feats[(None if typ == "class_il" else k, split_)])

    # signatures of every (vehicle, phase), and atoms for the coverage rule
    sigs, atoms, ccs = {}, {}, {}
    from core.signature import root_dataset
    first = next(l for row in train_loaders for l in row if l is not None)
    root = root_dataset(first.dataset)
    if id(root) not in LABELS:
        LABELS[id(root)] = np.asarray(root.targets if hasattr(root, "targets") else
                                      root.labels if hasattr(root, "labels") else
                                      [s[1] for s in root._samples])
    labels = LABELS[id(root)]
    for v in range(nv):
        for p, k in enumerate(sched):
            if train_loaders[v][p] is None:            # no data of this phase
                continue
            roots = subset_roots(train_loaders[v][p].dataset)
            Z = ctx_feat(k, "train")[roots]
            sigs[(v, p)] = sig_from(Z)
            atoms[(v, p)] = kmeans(Z.astype(np.float64), K_SUB, derive_seed(seed, v, p))
            ccs[(v, p)] = class_stats(Z, labels[roots])
    # balanced test vehicles: each true context's test shard, shuffled, in chunks of 200
    tests = []
    for k in range(max(sched) + 1):
        roots = subset_roots(global_test[k].dataset)
        Zt = ctx_feat(k, "test")[roots]
        order = np.random.default_rng(derive_seed(seed, 9000, k)).permutation(len(Zt))
        for i in range(0, len(order) - 199, 200):
            Zc = Zt[order[i:i + 200]].astype(np.float64)
            tests.append((k, sig_from(Zc), kmeans(Zc, K_SUB, i)))

    # separability: effect size between vehicle signatures, same true context vs different
    keys = sorted(sigs)
    within, cross = [], []
    for a, b in itertools.combinations(keys, 2):
        sa, sb = sigs[a], sigs[b]
        if a[0] == b[0] and sched[a[1]] == sched[b[1]]:
            continue                                   # the same vehicle's recurring data
        d = float(np.mean((sa.mu - sb.mu) ** 2 / ((sa.var + sb.var) / 2 + 1e-12)))
        (within if sched[a[1]] == sched[b[1]] else cross).append(d)
    pair = {"within_max": max(within) if within else 0.0, "within_p95": np.percentile(within, 95) if within else 0.0,
            "cross_min": min(cross), "cross_p5": np.percentile(cross, 5)}
    pair["separable"] = pair["within_max"] < pair["cross_min"]

    rows = []
    for name, make, needs_atoms in RULES:
        if ONLY and not name.startswith(ONLY):
            continue
        rule = make()
        log = []                                       # (phase, true context, context)
        for p, k in enumerate(sched):
            for _ in range(ROUNDS[nv]):
                for v in range(nv):
                    if (v, p) not in sigs:
                        continue
                    a = ccs[(v, p)] if needs_atoms == "cc" else atoms[(v, p)] if needs_atoms else None
                    log.append((p, k, rule.assign(sigs[(v, p)], (v, p), a)))
        log = [(p, k, rule.resolve(c)) for p, k, c in log]
        counts = Counter((c, k) for _, k, c in log)
        major = {}
        for (c, k), n in counts.items():
            if n > major.get(c, (0, None))[0]:
                major[c] = (n, k)
        contexts = sorted({c for _, _, c in log})
        cross = sum(n for (c, k), n in counts.items() if major[c][1] != k)
        frag = np.mean([len({c for _, kk, c in log if kk == k}) for k in set(sched)])
        # reuse: uploads of a returning true context sent to a context that held it before
        held, hit, tot = {}, 0, 0
        for p, k in enumerate(sched):
            cs = [c for pp, kk, c in log if pp == p]
            if k in held:
                tot += len(cs)
                hit += sum(c in held[k] for c in cs)
            held.setdefault(k, set()).update(cs)
        routed = []
        for k, s, at in tests:
            c = rule.route(s, at if needs_atoms is True else None)
            routed.append(c is not None and major.get(rule.resolve(c), (0, None))[1] == k)
        rows.append({
            "workload": workload, "type": typ, "split": split if split == "iid" else f"niid{alpha:g}",
            "vehicles": nv, "schedule": "".join(map(str, sched)), "rule": name,
            "contexts": len(contexts), "true_contexts": len(set(sched)), "frag": round(float(frag), 3),
            "purity": round(1 - cross / len(log), 4), "cross_uploads": cross,
            "reuse": round(hit / tot, 3) if tot else "", "route_acc": round(float(np.mean(routed)), 4),
            **{k: (round(float(v), 4) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in pair.items()},
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", default="cifar10,cifar100,gtsrb,mnist,eurosat,svhn")
    ap.add_argument("--quick", action="store_true", help="niid 0.5 only, 5 vehicles, distinct schedule")
    ap.add_argument("--only", default="", help="run only rules whose name starts with this (e.g. C5)")
    ap.add_argument("--out", default="rows.csv")
    args = ap.parse_args()
    global ONLY
    ONLY = args.only
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_config()
    comp = to_plain_dict(base.context.prototype.compression)
    maker = SignatureMaker(comp)
    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / args.out
    done = set()
    if out_csv.exists():
        done = {tuple(r[k] for k in ("workload", "type", "split", "vehicles", "schedule"))
                for r in csv.DictReader(open(out_csv))}

    splits = [("niid", 0.5)] if args.quick else [("iid", 0.5), ("niid", 0.1), ("niid", 0.5), ("niid", 1.0)]
    vehicles = [5] if args.quick else [5, 20]
    schedules = [[0, 1, 2, 3, 4]] if args.quick else [[0, 1, 2, 3, 4], [0, 1, 2, 0, 1]]
    for workload in args.workloads.split(","):
        train, _, meta = load_workload(workload, base.scenario.data_dir)
        encoder = ContextEncoder(meta["in_channels"], meta["input_size"]).to(device)
        for typ in ("class_il", "domain_il"):
            t0 = time.time()
            keys = [None] if typ == "class_il" else list(range(5))
            feats = {(k, s): projected_features(workload, k, s, base, encoder, maker, device)
                     for k in keys for s in ("train", "test")}
            print(f"[features] {workload} {typ}: {time.time() - t0:.0f}s", flush=True)
            for (split, alpha), nv, sched in itertools.product(splits, vehicles, schedules):
                key = (workload, typ, split if split == "iid" else f"niid{alpha:g}", str(nv), "".join(map(str, sched)))
                if key in done:
                    continue
                t0 = time.time()
                rows = run_setting(workload, typ, split, alpha, nv, sched, feats)
                new = not out_csv.exists()
                with open(out_csv, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                best = rows[0]
                print(f"  {key} ({time.time() - t0:.0f}s) {best['rule']}: {best['contexts']} ctx, frag {best['frag']}, "
                      f"purity {best['purity']}, route {best['route_acc']} | D within max {best['within_max']} "
                      f"< cross min {best['cross_min']}: {best['separable']}", flush=True)


if __name__ == "__main__":
    main()
