import os
import sys

# Prevent PyTorch virtual memory fragmentation in long multi-phase FL runs
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Pretrained weights are cached inside the repository (gitignored); Ray workers inherit this.
os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".torch"))

# Comment below if you want Ray Warnings and Logs
os.environ["RAY_BACKEND_LOG_LEVEL"] = "fatal"

# Patch to ensure padding can be done to datasets -> Caused by old Torch Vesions
import collections
import collections.abc
collections.Sequence = collections.abc.Sequence

import subprocess
import warnings
from datetime import datetime
from pathlib import Path

import ray
import torch
import wandb
from omegaconf import OmegaConf

from utils.config import ConfigError, load_config_from_argv, resolve_pretrained
from utils.data_loader import get_data_loaders
from utils.logger import generate_run_name
from utils.run_log import capture_output
from utils.model_factory import get_model_fn
from utils.seeding import seed_everything
from utils.threshold_utils import resolve_context_threshold
from runners.async_runner import run_async_simulation
from runners.sync_runner import run_sync_simulation

warnings.filterwarnings("ignore", category=DeprecationWarning)


def git_state():
    """(commit hash, dirty flag) of the working tree, or (None, None) outside a git checkout."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def prepare_run_directory(cfg) -> Path:
    """Creates outputs/<timestamp>_<run_name>_<mode>/."""
    output_root = Path(cfg.logging.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    run_dir = output_root / f"{timestamp}_{generate_run_name(cfg)}_{cfg.mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main():
    tees = capture_output()  # stdout/stderr -> also <run_dir>/stdout.log once the run directory exists
    print("=" * 60)
    print("AutoFL: Federated Learning Simulation")
    print("=" * 60)

    try:
        cfg = load_config_from_argv()
    except ConfigError as e:
        print(e, file=sys.stderr)
        sys.exit(2)

    seed_everything(cfg.seed, cfg.deterministic)
    cfg.runtime.git_commit, cfg.runtime.git_dirty = git_state()

    is_async = cfg.mode == "async"
    num_phases = cfg.scenario.num_phases
    if num_phases > 1:
        print(f"\n[Continual Learning] ENABLED: Operating in Phase-Wise FCL Mode ({num_phases})")
    else:
        print("\n[Continual Learning] DISABLED: Operating in standard Static FL mode. SINGULAR PHASE")
    print(f"[Seed] {cfg.seed} (deterministic kernels: {cfg.deterministic})")

    # Using Ray for homogenous bottlenecks across sync and async
    ray_init_args = {"ignore_reinit_error": True, "include_dashboard": False}
    max_concurrency = cfg.resources.max_concurrency
    if max_concurrency is not None:
        ray_init_args["num_cpus"] = max_concurrency * cfg.resources.num_cpus
        ray_init_args["num_gpus"] = max_concurrency * cfg.resources.num_gpus
        print(f"\n[Ray] Manual bottleneck: Capping at {max_concurrency} concurrent vehicles.")
    else:
        print("\n[Ray] Unconstrained mode: Utilizing all available system hardware.")
    if not ray.is_initialized():
        ray.init(**ray_init_args)

    # Hardware
    if cfg.resources.num_gpus > 0.0 and torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Data
    print(f"\n[System] Loading {cfg.scenario.workload} Dataset..")
    train_loaders, test_loaders, global_test_loaders, metadata = get_data_loaders(cfg)
    cfg.runtime.num_classes = metadata["num_classes"]
    cfg.runtime.in_channels = metadata["in_channels"]
    cfg.runtime.input_size = metadata["input_size"]
    print(f"[System] Auto-configured model inputs: {cfg.runtime.in_channels} channels, {cfg.runtime.num_classes} classes.")

    # Model (built once here, before the Ray workers start, so pretrained weights are cached first)
    cfg.runtime.pretrained = resolve_pretrained(cfg)
    print(f"[Model] Initialisation: {'ImageNet-pretrained' if cfg.runtime.pretrained else 'from scratch'} (model.init={cfg.model.init})")
    model_fn = get_model_fn(cfg)
    test_model = model_fn()
    print(f"[Model] Successfully initialized {cfg.model.name} for {cfg.runtime.num_classes} classes.")

    if cfg.runtime.presets:
        print(f"[Config] Presets: {', '.join(cfg.runtime.presets)}")
    no_ctx = "OFF (one shared adapter)" if cfg.adapters.enabled else "OFF"
    print(f"[Method] context: {'on' if cfg.context.enabled else no_ctx} | "
          f"adapters: {'base + per-context adapter' if cfg.adapters.enabled else 'OFF (one shared model)'} | "
          f"LoRA: {'on' if cfg.adapters.lora.enabled else 'off'} | BN recalibration: {cfg.client.bn_recalibration} | "
          f"scheduler: {cfg.scheduler.strategy}")
    if cfg.mode == "async":
        print(f"[Clock] {cfg.asynchronous.clock} | budget {cfg.asynchronous.budget:g}s | "
              f"staleness in {cfg.asynchronous.staleness}")
    if cfg.mode == "sync":
        print("[Method] mode=sync runs Flower FedAvg on the whole model: context, adapters, base/adapter mixing "
              "and scheduler settings are not used by the sync runner yet (roadmap step 8).")

    # Context threshold (auto -> regression formula): only the cosine rule (and the sync runner's
    # context log) use it, and only when contexts are identified at all
    if cfg.context.enabled and (cfg.context.rule == "cosine" or cfg.mode == "sync"):
        resolve_context_threshold(cfg, test_model, global_test_loaders, device)
    elif cfg.context.enabled:
        print(f"[Context] signature={cfg.context.signature} rule={cfg.context.rule} k={cfg.context.k} "
              f"(context.threshold unused)")
    else:
        print("[Context] disabled (context.enabled=false): every vehicle uses context 0")
    del test_model

    # Run directory + full record of what ran (after threshold resolution, so tau is concrete)
    run_dir = prepare_run_directory(cfg)
    for tee in tees:
        tee.attach(run_dir / "stdout.log")
    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    print("Configuration:\n" + OmegaConf.to_yaml(cfg))
    print(f"[Run] Output directory: {run_dir}")
    if cfg.runtime.git_dirty:
        print("[Run] WARNING: working tree has uncommitted changes; the commit hash alone does not reproduce this run.")

    wandb_enabled = cfg.wb.mode != "disabled"
    if wandb_enabled:
        wandb.init(
            entity=cfg.wb.entity,
            project=cfg.wb.project,
            name=generate_run_name(cfg),
            group=cfg.wb.group,
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.wb.mode,
        )
        print(f"[WandB] Initialized: {wandb.run.name}")
    else:
        print("[WandB] Disabled")

    # Route to runner
    runner_args = dict(
        cfg=cfg,
        model_fn=model_fn,
        train_loaders=train_loaders,
        test_loaders=test_loaders,
        global_test_loaders=global_test_loaders,
        device=device,
        wandb_enabled=wandb_enabled,
        run_dir=run_dir,
    )
    if is_async:
        print("\n[Router] Launching Asynchronous Simulation")
        results = run_async_simulation(**runner_args)
    else:
        print("\n[Router] Launching Synchronous Simulation...")
        results = run_sync_simulation(**runner_args)

    # Final evaluation (final/* keys, see METRICS.md), unfiltered
    results = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in results.items()}
    results_path = run_dir / "results.yaml"
    OmegaConf.save(OmegaConf.create(results), results_path)
    if "final/eval/accuracy" in results:
        print(f"\n[Final] eval/accuracy {results['final/eval/accuracy']:.4f}"
              + (f" | eval/oracle/accuracy {results['final/eval/oracle/accuracy']:.4f}"
                 if "final/eval/oracle/accuracy" in results else ""))
    print(f"Results saved to: {results_path}")

    if ray.is_initialized():
        print("\n[Cleanup] Shutting down Ray cluster")
        ray.shutdown()
    if wandb_enabled:
        wandb.finish()


if __name__ == "__main__":
    main()
