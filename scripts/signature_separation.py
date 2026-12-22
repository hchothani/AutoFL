"""
Signature separation: can a cosine threshold tell "same context" from "new context"?

For every (vehicle, phase) of a scenario, the vehicle's data signature (prototype after the full
client + server pipeline, compression as configured) is computed with
  reference  one fixed, shared model: the RSU's initial model (pretrained or seeded random init)
  trained    the vehicle's own model after local training from that initial model (the current
             design: each upload's signature comes from the model that produced it)
and the cosine distances are split into within-phase pairs (same context: should merge) and
cross-phase pairs (different context: should open a new one). A threshold can only work when
max(within) < min(cross); the report gives both distributions, the gap and the best achievable
pairwise accuracy of any single threshold.

Usage
  python scripts/signature_separation.py --exp config/experiments/benchmark_24/resnet18_cifar10_5c_iid.yaml \
      [--no-trained] context.prototype.compression.enabled=true
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training import compute_prototype, load_arrays, local_train, model_arrays  # noqa: E402
from utils.config import load_config, resolve_pretrained, to_plain_dict  # noqa: E402
from utils.data_loader import get_data_loaders  # noqa: E402
from utils.model_factory import get_model_fn  # noqa: E402
from utils.prototypes import cosine_distance, server_normalize  # noqa: E402
from utils.seeding import seed_everything  # noqa: E402


def split_stats(sigs, keys):
    within, cross = [], []
    for (a, ka), (b, kb) in itertools.combinations(zip(sigs, keys), 2):
        d = cosine_distance(a, b)
        (within if ka[1] == kb[1] else cross).append(d)
    within, cross = np.array(within), np.array(cross)
    # best single threshold: classify pair as "same" iff d <= tau
    cands = np.unique(np.concatenate([within, cross]))
    best_acc, best_tau = 0.0, None
    for tau in cands:
        acc = ((within <= tau).sum() + (cross > tau).sum()) / (len(within) + len(cross))
        if acc > best_acc:
            best_acc, best_tau = acc, float(tau)
    q = lambda a, p: float(np.quantile(a, p)) if len(a) else float("nan")
    return {
        "within_mean": float(within.mean()), "within_p95": q(within, 0.95), "within_max": float(within.max()),
        "cross_min": float(cross.min()), "cross_p05": q(cross, 0.05), "cross_mean": float(cross.mean()),
        "gap": float(cross.min() - within.max()), "best_pair_acc": float(best_acc), "best_tau": best_tau,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--no-trained", action="store_true", help="skip the trained-model signatures")
    ap.add_argument("--out", default="outputs/signature_separation")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config("config/config.yaml", args.exp, list(args.overrides))
    seed_everything(cfg.seed, cfg.deterministic)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_loaders, _, _, meta = get_data_loaders(cfg)
    cfg.runtime.num_classes, cfg.runtime.in_channels, cfg.runtime.input_size = (
        meta["num_classes"], meta["in_channels"], meta["input_size"])
    model = get_model_fn(cfg)().to(device)
    init = model_arrays(model)
    comp = to_plain_dict(cfg.context.prototype.compression)
    opt = to_plain_dict(cfg.client.optimizer)

    keys, ref, trained = [], [], []
    for p in range(cfg.scenario.num_phases):
        for v, loaders in enumerate(train_loaders):
            loader = loaders[p]
            if loader is None or len(loader.dataset) == 0:
                continue
            keys.append((v, p))
            load_arrays(model, init)
            ref.append(server_normalize(compute_prototype(model, loader, device, comp)))
            if not args.no_trained:
                local_train(model, loader, cfg.client.local_epochs, opt, device, cfg.client.norm_mode)
                trained.append(server_normalize(compute_prototype(model, loader, device, comp)))

    name = Path(args.exp).stem + ("_comp" if comp.get("enabled") else "_nocomp")
    tau = cfg.context.threshold
    report = {"name": name, "pretrained": resolve_pretrained(cfg), "threshold_cfg": tau,
              "reference": split_stats(ref, keys)}
    if trained:
        report["trained"] = split_stats(trained, keys)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(report, indent=1))
    for kind in ("reference", "trained"):
        if kind in report:
            r = report[kind]
            print(f"[sep] {name:34s} {kind:9s} within mean {r['within_mean']:.3f} max {r['within_max']:.3f} | "
                  f"cross min {r['cross_min']:.3f} mean {r['cross_mean']:.3f} | gap {r['gap']:+.3f} | "
                  f"best pair acc {r['best_pair_acc']:.3f} @ tau {r['best_tau']:.3f}")


if __name__ == "__main__":
    main()
