"""
Learnability diagnostics: which part of the framework stops a model from learning?

A sequential, deterministic simulation of the asynchronous RSU on ONE phase (default phase 0),
built from the real components (core.training.local_train / compute_prototype, core.server.RSUServer,
the FedAsync strategy). W vehicles are always "in flight": each trains from the model it was
dispatched, so updates arrive version-stale exactly as with W parallel workers. Staleness for the
mixing formula is the measured local-training time x W (what a vehicle would wait with W parallel
workers sharing the GPU), or a fixed value via --tdiff.

Modes
  local     E1  one vehicle trains repeatedly on its own data, no FL
  fedasync  E2  one global model, every upload mixed in whole (FedAsync, alpha=--alpha)
  bank          the framework: RSUServer (base + per-context adapters). Variants via overrides,
                e.g. context.threshold=2 (force one context), base.mixing_alpha=..., adapters.lora.enabled=false
                --lora-agg product: mix LoRA as the dense product B@A and re-factor by SVD (E4)

Every evaluation reports
  served   accuracy of the model the RSU would hand out (bank: the context holding most uploads)
  bn_recal served model with BatchNorm running statistics re-estimated on vehicle-0 training data (E5)
  local    accuracy of the vehicle model that was just trained (before the RSU mixes it in)
against the phase's chance level (1 / classes in the phase).

Usage
  python scripts/learnability.py --name E3a --mode bank --exp config/experiments/benchmark_24/resnet18_cifar10_5c_iid.yaml \
      --updates 60 context.threshold=2
"""

import argparse
import copy
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays  # noqa: E402

from core.aggregation import make_strategy_factory  # noqa: E402
from core.server import RSUServer  # noqa: E402
from core.training import compute_prototype, load_arrays, local_train, model_arrays  # noqa: E402
from utils.config import load_config, to_plain_dict  # noqa: E402
from utils.data_loader import get_data_loaders, get_labels  # noqa: E402
from utils.model_factory import get_model_fn  # noqa: E402
from utils.prototypes import unpack_batch  # noqa: E402
from utils.seeding import seed_everything  # noqa: E402


# ── evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        x, y = unpack_batch(batch, device)
        if x is None:
            continue
        correct += int(model(x).argmax(1).eq(y).sum())
        total += int(y.numel())
    return correct / max(total, 1)


@torch.no_grad()
def bn_recalibrated(model, loader, device, batches: int = 50):
    """Copy of `model` whose BatchNorm running stats are re-estimated from `loader` (labels unused)."""
    m = copy.deepcopy(model)
    bns = [mod for mod in m.modules() if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return m
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average
    m.train()
    for i, batch in enumerate(loader):
        if i >= batches:
            break
        x, _ = unpack_batch(batch, device)
        if x is not None:
            m(x)
    return m


# ── LoRA product aggregation (E4) ─────────────────────────────────────────────

def lora_pairs(keys):
    """[(idx_A, idx_B)] positions (within `keys`) of matching lora_A / lora_B weights."""
    pos = {k: i for i, k in enumerate(keys)}
    pairs = []
    for k, i in pos.items():
        if "lora_A" in k:
            kb = k.replace("lora_A", "lora_B")
            if kb in pos:
                pairs.append((i, pos[kb]))
    return pairs


def mix_lora_product(old, new, w, pairs):
    """(1-w)*old + w*new for every array, except LoRA pairs: the dense update B@A is mixed and
    re-factored to the same rank by SVD (split sqrt(S) between the factors)."""
    out = [((1 - w) * o + w * n).astype(o.dtype) if np.issubdtype(o.dtype, np.floating) else n
           for o, n in zip(old, new)]
    for ia, ib in pairs:
        A0, B0, A1, B1 = old[ia], old[ib], new[ia], new[ib]
        r = A0.shape[0]
        a_shape, b_shape = A0.shape, B0.shape
        d0 = B0.reshape(b_shape[0], r) @ A0.reshape(r, -1)
        d1 = B1.reshape(b_shape[0], r) @ A1.reshape(r, -1)
        u, s, vt = np.linalg.svd((1 - w) * d0 + w * d1, full_matrices=False)
        sq = np.sqrt(s[:r])
        out[ib] = (u[:, :r] * sq).reshape(b_shape).astype(B0.dtype)
        out[ia] = (sq[:, None] * vt[:r]).reshape(a_shape).astype(A0.dtype)
    return out


def install_product_aggregation(server: RSUServer, keys):
    bank = server.adapters
    adapter_keys = [keys[i] for i in bank.adapter_idx]
    pairs = lora_pairs(adapter_keys)
    print(f"[E4] LoRA product aggregation on {len(pairs)} LoRA pairs")
    original = bank.update_adapter

    def update_adapter(context, inc_adapter, staleness, num_examples, phase_samples):
        if context not in bank.adapters:
            return original(context, inc_adapter, staleness, num_examples, phase_samples)
        st = bank.adapter_strategies[context]
        st.total_samples = phase_samples
        w = st.fedasync_mixing_alpha
        if st.use_staleness:
            w *= st.get_staleness_weight_coeff_fedasync_poly(t_diff=staleness)
        if st.use_sample_weighing:
            w *= st.get_sample_weight_coeff(num_examples)
        old = parameters_to_ndarrays(bank.adapters[context])
        bank.adapters[context] = ndarrays_to_parameters(mix_lora_product(old, inc_adapter, w, pairs))
        return 0.0

    bank.update_adapter = update_adapter


# ── simulation ────────────────────────────────────────────────────────────────

def make_fit_res(arrays, n, proto):
    metrics = {"loss": 0.0}
    if proto is not None:
        metrics["prototype"] = json.dumps(np.asarray(proto, dtype=np.float32).tolist())
    return FitRes(status=Status(code=Code.OK, message="ok"), parameters=ndarrays_to_parameters(arrays),
                  num_examples=n, metrics=metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=("local", "fedasync", "bank"), required=True)
    ap.add_argument("--exp", default=None, help="experiment config (e.g. a benchmark_24 yaml)")
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--inflight", type=int, default=None, help="W (default asynchronous.max_workers)")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.9, help="fedasync mode: mixing alpha")
    ap.add_argument("--tdiff", type=float, default=None, help="fixed staleness seconds (default measured x W)")
    ap.add_argument("--lora-agg", choices=("factors", "product"), default="factors")
    ap.add_argument("--out", default="outputs/learnability")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config("config/config.yaml", args.exp, ["eval.routing=oracle", "eval.primary=oracle", *args.overrides])
    if cfg.context.threshold == "auto":
        cfg.context.threshold = 2.0 if args.mode == "bank" else 0.35
        print("[learnability] context.threshold=auto -> 2.0 (single context); pass a number to change")
    seed_everything(cfg.seed, cfg.deterministic)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_loaders, _, test_loaders, meta = get_data_loaders(cfg)
    cfg.runtime.num_classes, cfg.runtime.in_channels, cfg.runtime.input_size = (
        meta["num_classes"], meta["in_channels"], meta["input_size"])
    model_fn = get_model_fn(cfg)
    model = model_fn().to(device)
    keys = list(model.state_dict().keys())

    P, V = args.phase, cfg.scenario.num_vehicles
    W = args.inflight or min(cfg.asynchronous.max_workers, V)
    test_loader = test_loaders[P]
    classes_in_phase = len(set(int(y) for y in get_labels(test_loader.dataset)))
    chance = 1.0 / classes_in_phase
    recal_loader = train_loaders[0][P]
    phase_total = [sum(len(l[p].dataset) for l in train_loaders) for p in range(cfg.scenario.num_phases)]
    comp = to_plain_dict(cfg.context.prototype.compression)
    opt = to_plain_dict(cfg.client.optimizer)

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(entity=cfg.wb.entity, project="autofl-hdev-test", group="learnability",
                         name=f"{args.name}-{cfg.model.name}-{cfg.scenario.workload}",
                         config={"args": vars(args), **to_plain_dict(cfg)})

    print(f"[learnability] {args.name}: mode={args.mode} model={cfg.model.name} data={cfg.scenario.workload} "
          f"phase={P} classes={classes_in_phase} chance={chance:.3f} vehicles={V} in-flight={W} updates={args.updates}")

    server, strategy, global_arrays = None, None, None
    if args.mode == "bank":
        server = RSUServer(cfg, model, V, phase_total, verbose=False)
        if args.lora_agg == "product":
            install_product_aggregation(server, keys)
    elif args.mode == "fedasync":
        strategy = make_strategy_factory(cfg.aggregation, V)(phase_total[P], args.alpha)
        global_arrays = model_arrays(model)

    def dispatch(v):
        if args.mode == "bank":
            return parameters_to_ndarrays(server.params_for_dispatch(v))
        if args.mode == "fedasync":
            return [a.copy() for a in global_arrays]
        return None

    def served_model():
        if args.mode == "bank":
            contexts, mat = server.assignment_matrix()
            ctx = contexts[int(np.argmax(mat[:, P]))] if len(contexts) else server.adapters.default_context()
            load_arrays(model, parameters_to_ndarrays(server.adapters.compose(ctx)))
            return model
        if args.mode == "fedasync":
            load_arrays(model, global_arrays)
            return model
        return model  # local: the vehicle's own model

    local_model = model_fn().to(device)
    if args.mode == "local":
        local_model = model  # E1: a single persistent vehicle model
    inflight = deque((v, dispatch(v)) for v in range(W))
    next_vehicle = W % V
    log = []
    t_start = time.time()

    for u in range(1, args.updates + 1):
        v, params = inflight.popleft() if args.mode != "local" else (0, None)
        if params is not None:
            load_arrays(local_model, params)
        loader = train_loaders[v][P]
        t0 = time.time()
        loss = local_train(local_model, loader, cfg.client.local_epochs, opt, device, cfg.client.norm_mode)
        dur = time.time() - t0
        t_diff = args.tdiff if args.tdiff is not None else dur * W

        do_eval = u % args.eval_every == 0 or u == args.updates
        local_acc = accuracy(local_model, test_loader, device) if do_eval else None

        if args.mode == "bank":
            proto = compute_prototype(local_model, loader, device, comp)
            server.handle_update(v, make_fit_res(model_arrays(local_model), len(loader.dataset), proto), P, t_diff)
        elif args.mode == "fedasync":
            global_arrays = parameters_to_ndarrays(strategy.average(
                ndarrays_to_parameters(global_arrays), ndarrays_to_parameters(model_arrays(local_model)),
                t_diff, len(loader.dataset)))

        if args.mode != "local":
            inflight.append((next_vehicle, dispatch(next_vehicle)))
            next_vehicle = (next_vehicle + 1) % V

        if do_eval:
            m = served_model()
            served = accuracy(m, test_loader, device)
            recal = accuracy(bn_recalibrated(m, recal_loader, device), test_loader, device)
            row = {"update": u, "loss": round(loss, 4), "served": round(served, 4), "bn_recal": round(recal, 4),
                   "local": round(local_acc, 4), "t_diff": round(t_diff, 1),
                   "contexts": server.num_contexts if server else None, "elapsed": round(time.time() - t_start, 1)}
            log.append(row)
            print(f"  u={u:3d} loss {loss:.3f} | served {served:.3f} (x{served / chance:.2f} chance) "
                  f"| bn_recal {recal:.3f} | local {local_acc:.3f} | t_diff {t_diff:.1f}s"
                  + (f" | contexts {server.num_contexts}" if server else ""))
            if run:
                run.log({k: v for k, v in row.items() if v is not None} | {"chance": chance})

    final = log[-1]
    summary = {"name": args.name, "mode": args.mode, "model": cfg.model.name, "workload": cfg.scenario.workload,
               "phase": P, "chance": chance, "overrides": args.overrides, "lora_agg": args.lora_agg,
               "alpha": args.alpha if args.mode == "fedasync" else None, "final": final, "log": log}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1))
    print(f"[learnability] {args.name} FINAL served {final['served']:.3f} (x{final['served'] / chance:.2f} chance) "
          f"bn_recal {final['bn_recal']:.3f} local {final['local']:.3f}")
    if run:
        run.summary.update({"final_" + k: v for k, v in final.items() if v is not None})
        run.finish()


if __name__ == "__main__":
    main()
