"""
Context-detection bake-off: which signature + decision rule identifies contexts online, for every
model x dataset x split, with ONE global constant and no test data?

Signature encoders (features = classifier input, computed on un-augmented vehicle data)
  init      the task model's initial weights, frozen (pretrained for ResNet, random for SimpleCNN)
  ctx       a separate frozen ImageNet ResNet-18 used only for context detection (SimpleCNN runs)
  trained   the vehicle's own model after local training from init (current design; 5-vehicle runs)

Decision rules (the RSU sees uploads one at a time; nearest context c*, open a new one if the
statistic exceeds the threshold; merges update the context)
  cos_fixed   current rule: cosine distance of mean signatures (current pipeline incl. compression),
              fixed tau (the auto value), EMA prototype                      [baseline]
  cos_ratio   (a)  same distance, threshold = k x the vehicle's split-half distance (cosine distance
              between the signatures of two random halves of its own data: its sampling noise in
              this feature space), so the scale of the space never matters
  t2          (a)+(c) per-dimension mean + variance; statistic = mean over dims of the two-sample t^2
              between vehicle and context (pooled sufficient statistics); ~1 when both come from the
              same distribution; threshold k
  coverage    (b2) vehicle sends K sub-cluster centroids (k-means) + weights; statistic = weighted mean
              distance of its centroids to the nearest component of the context (one-sided: is the
              vehicle's data covered by the context?); threshold = k x its split-half coverage;
              merges add the centroids as components
  (b3, accept over-splitting, is read off the fragmentation column)

Per configuration x encoder x rule x k
  contexts   number opened                        mixed  uploads in a context whose majority phase
  frag       mean contexts per phase                     is another phase (cross-phase merges: harmful)
  route      unlabeled test chunks (eval.vehicle_size samples) routed to the nearest context by the
             same statistic; correct if that context's majority phase is the chunk's phase

Usage
  python scripts/context_detection_bakeoff.py --exp config/experiments/benchmark_24/resnet18_cifar10_5c_iid.yaml \
      [--encoders init,ctx,trained] context.prototype.compression.enabled=true
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training import load_arrays, local_train, model_arrays  # noqa: E402
from models.resnet import resnet18  # noqa: E402
from utils.compression_utils import find_classifier_module, get_orthogonal_projection_matrix  # noqa: E402
from utils.config import load_config, to_plain_dict  # noqa: E402
from utils.data_loader import get_data_loaders  # noqa: E402
from utils.model_factory import get_model_fn  # noqa: E402
from utils.prototypes import cosine_distance, finalize_prototype, unpack_batch  # noqa: E402
from utils.seeding import seed_everything  # noqa: E402

K_SUB = 8
RULES = {
    "cos_fixed": [None],
    "cos_ratio": [1, 2, 4, 8, 16],
    "t2": [2, 4, 8, 16, 32, 64],
    "coverage": [0.25, 0.5, 1, 2],
}


# ── data / features ───────────────────────────────────────────────────────────

def root_dataset(ds):
    while hasattr(ds, "dataset"):
        ds = ds.dataset
    return ds


@torch.no_grad()
def features(model, dataset, device, batch_size=256):
    """Per-sample classifier-input features (float64 numpy) of a dataset, eval mode."""
    model.eval()
    out = []
    head = find_classifier_module(model)
    grab = {}
    h = head.register_forward_hook(lambda m, i, o: grab.__setitem__("f", i[0]))
    try:
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
        for batch in loader:
            x, _ = unpack_batch(batch, device)
            if x is None:
                continue
            model(x)
            out.append(grab["f"].flatten(1).double().cpu().numpy())
    finally:
        h.remove()
    return np.concatenate(out)


def kmeans(X, k, rng, iters=25):
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    k = min(k, len(X))
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):  # k-means++
        d = np.min([1 - X @ c for c in centers], axis=0).clip(min=0)
        p = d / d.sum() if d.sum() > 0 else None
        centers.append(X[rng.choice(len(X), p=p)])
    C = np.array(centers)
    for _ in range(iters):
        assign = np.argmax(X @ C.T, axis=1)
        for j in range(k):
            m = X[assign == j]
            if len(m):
                c = m.mean(0)
                C[j] = c / max(np.linalg.norm(c), 1e-12)
    assign = np.argmax(X @ C.T, axis=1)
    w = np.bincount(assign, minlength=k) / len(X)
    return C[w > 0], w[w > 0]


def coverage(Cv, wv, comps):
    sims = Cv @ comps.T
    return float(np.sum(wv * (1 - sims.max(axis=1))))


class Stats:
    """Everything a vehicle (or test chunk) would send for each rule."""

    def __init__(self, X, comp_cfg, W, rng):
        self.n = len(X)
        self.sig = finalize_prototype(X.mean(0), comp_cfg).astype(np.float64)
        Z = X @ W.T if W is not None else X
        self.mu, self.var = Z.mean(0), Z.var(0) + 1e-12
        self.C, self.w = kmeans(Z, K_SUB, rng)
        perm = rng.permutation(self.n)
        a, b = perm[: self.n // 2], perm[self.n // 2:]
        self.half_cos = cosine_distance(finalize_prototype(X[a].mean(0), comp_cfg).astype(np.float64),
                                        finalize_prototype(X[b].mean(0), comp_cfg).astype(np.float64))
        Ca, wa = kmeans(Z[a], K_SUB, rng)
        Cb, wb = kmeans(Z[b], K_SUB, rng)
        self.half_cov = 0.5 * (coverage(Ca, wa, Cb) + coverage(Cb, wb, Ca))


# ── online context identification ─────────────────────────────────────────────

class Bank:
    def __init__(self, rule, k, tau_fixed, ema=0.9):
        self.rule, self.k, self.tau, self.ema = rule, k, tau_fixed, ema
        self.ctx = []      # per context: dict of rule state
        self.phases = []   # per context: list of phases of merged uploads

    def stat(self, s, c):
        if self.rule in ("cos_fixed", "cos_ratio"):
            return cosine_distance(s.sig, c["proto"])
        if self.rule == "t2":
            n_c = c["n"]
            mu_c = c["sum"] / n_c
            var_c = c["sumsq"] / n_c - mu_c ** 2
            pooled = (var_c * n_c + s.var * s.n) / (n_c + s.n) + 1e-12
            return float(np.mean((s.mu - mu_c) ** 2 / (pooled * (1 / s.n + 1 / n_c))))
        return coverage(s.C, s.w, c["comps"])

    def threshold(self, s):
        if self.rule == "cos_fixed":
            return self.tau
        if self.rule == "cos_ratio":
            return self.k * s.half_cos
        if self.rule == "t2":
            return self.k
        return self.k * s.half_cov

    def _new(self, s, phase):
        self.ctx.append({"proto": s.sig.copy(), "n": s.n, "sum": s.mu * s.n,
                         "sumsq": (s.var + s.mu ** 2) * s.n, "comps": s.C.copy()})
        self.phases.append([phase])

    def upload(self, s, phase):
        if not self.ctx:
            return self._new(s, phase)
        d = [self.stat(s, c) for c in self.ctx]
        j = int(np.argmin(d))
        if d[j] > self.threshold(s):
            return self._new(s, phase)
        c = self.ctx[j]
        p = self.ema * c["proto"] + (1 - self.ema) * s.sig
        c["proto"] = p / max(np.linalg.norm(p), 1e-12)
        c["n"] += s.n
        c["sum"] = c["sum"] + s.mu * s.n
        c["sumsq"] = c["sumsq"] + (s.var + s.mu ** 2) * s.n
        c["comps"] = np.concatenate([c["comps"], s.C])
        self.phases[j].append(phase)

    def route(self, s):
        return int(np.argmin([self.stat(s, c) for c in self.ctx]))

    def majority(self, j):
        return int(np.bincount(self.phases[j]).argmax())


def simulate(vehicle_stats, test_stats, num_phases, rule, k, tau_fixed, passes=2):
    bank = Bank(rule, k, tau_fixed)
    for p in range(num_phases):
        for _ in range(passes):
            for s in vehicle_stats[p]:
                bank.upload(s, p)
    mixed = sum(len(ph) - np.bincount(ph).max() for ph in bank.phases)
    frag = np.mean([sum(1 for ph in bank.phases if p in ph) for p in range(num_phases)])
    route = None
    if test_stats is not None:
        hits = [bank.majority(bank.route(s)) == p for p in range(num_phases) for s in test_stats[p]]
        route = float(np.mean(hits))
    return {"contexts": len(bank.ctx), "mixed": int(mixed), "frag": float(frag), "route": route}


# ── main ──────────────────────────────────────────────────────────────────────

def context_encoder(cfg, device):
    m = resnet18(num_classes=cfg.runtime.num_classes, in_channels=cfg.runtime.in_channels,
                 input_size=cfg.runtime.input_size, pretrained=True)
    return m.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--encoders", default="init,ctx,trained")
    ap.add_argument("--out", default="outputs/context_bakeoff")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config("config/config.yaml", args.exp, list(args.overrides))
    seed_everything(cfg.seed, cfg.deterministic)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_loaders, _, test_loaders, meta = get_data_loaders(cfg)
    cfg.runtime.num_classes, cfg.runtime.in_channels, cfg.runtime.input_size = (
        meta["num_classes"], meta["in_channels"], meta["input_size"])
    P, V = cfg.scenario.num_phases, cfg.scenario.num_vehicles
    comp = to_plain_dict(cfg.context.prototype.compression)
    tau_fixed = 0.35  # what threshold=auto resolved to in every run so far

    train_root = root_dataset(train_loaders[0][0].dataset)
    aug_tf, clean_tf = train_root.transform, root_dataset(test_loaders[0].dataset).transform

    # Test chunks (unlabeled test vehicles), seeded like the evaluator
    chunks = []
    for p in range(P):
        n = len(test_loaders[p].dataset)
        perm = rng.permutation(n)
        size = cfg.eval.vehicle_size
        chunks.append([torch.utils.data.Subset(test_loaders[p].dataset, perm[i:i + size].tolist())
                       for i in range(0, n, size) if len(perm[i:i + size]) >= size // 2])

    model_fn = get_model_fn(cfg)
    is_resnet = cfg.model.name.startswith("resnet")
    wanted = args.encoders.split(",")
    encoders = [e for e in wanted if not (e == "ctx" and is_resnet) and not (e == "trained" and V > 5)]

    name = Path(args.exp).stem
    results = {"name": name, "rows": []}
    for enc in encoders:
        train_root.transform = clean_tf
        if enc == "ctx":
            model = context_encoder(cfg, device)
        else:
            model = model_fn().to(device)
        init = model_arrays(model)
        X0 = features(model, train_loaders[0][0].dataset, device)
        W = get_orthogonal_projection_matrix(X0.shape[1], comp["target_dim"], comp["seed"]) \
            if comp.get("enabled") and X0.shape[1] > comp["target_dim"] else None

        vstats = [[] for _ in range(P)]
        for p in range(P):
            for v in range(V):
                loader = train_loaders[v][p]
                if loader is None or len(loader.dataset) < 4:
                    continue
                if enc == "trained":
                    load_arrays(model, init)
                    train_root.transform = aug_tf
                    local_train(model, loader, cfg.client.local_epochs, to_plain_dict(cfg.client.optimizer),
                                device, cfg.client.norm_mode)
                    train_root.transform = clean_tf
                vstats[p].append(Stats(features(model, loader.dataset, device), comp, W, rng))
        tstats = None
        if enc != "trained":  # trained: each test vehicle would need every context's model
            tstats = [[Stats(features(model, c, device), comp, W, rng) for c in chunks[p]] for p in range(P)]
        train_root.transform = aug_tf

        for rule, ks in RULES.items():
            if enc == "trained" and rule not in ("cos_fixed", "cos_ratio"):
                continue
            for k in ks:
                r = simulate(vstats, tstats, P, rule, k, tau_fixed)
                row = {"encoder": enc, "rule": rule, "k": k, **r}
                results["rows"].append(row)
                print(f"[bake] {name:28s} {enc:7s} {rule:9s} k={str(k):4s} contexts {r['contexts']:3d} "
                      f"mixed {r['mixed']:3d} frag {r['frag']:5.2f} route "
                      + (f"{r['route']:.3f}" if r["route"] is not None else "  n/a"), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
