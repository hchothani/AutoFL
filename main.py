import ray
import sys
import os

# Prevent PyTorch virtual memory fragmentation in long multi-phase FL runs
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Comment below if you want Ray Warnings and Logs
os.environ["RAY_BACKEND_LOG_LEVEL"] = "fatal"

# Patch to ensure padding can be done to datasets -> Caused by old Torch Vesions
import collections
import collections.abc
collections.Sequence = collections.abc.Sequence

import atexit
from datetime import datetime
from pathlib import Path
import warnings
import torch
import wandb
from omegaconf import OmegaConf

# Keep your existing imports
from utils.model_factory import validate_config, get_model_fn
from utils.latency_simulator import init_runtime_recorder, flush_runtime_recorder

# Import our reorganized modules
from utils.data_loader import get_data_loaders
from utils.logger import generate_run_name
from runners.async_runner import get_async_config, run_async_simulation
from runners.sync_runner import run_sync_simulation
from utils.threshold_utils import resolve_context_threshold

warnings.filterwarnings("ignore", category=DeprecationWarning)

def load_cfg():
    """Load configuration from base and experiment configs."""
    base_cfg = OmegaConf.load("config/config.yaml")
    exp_cfg = None
    if "--config-path" in sys.argv and "--config-name" in sys.argv:
        cfg_path = sys.argv[sys.argv.index("--config-path") + 1]
        cfg_name = sys.argv[sys.argv.index("--config-name") + 1]
        clean_cfg_name = cfg_name[:-5] if cfg_name.endswith(".yaml") else cfg_name
        candidate = os.path.join(cfg_path, f"{clean_cfg_name}.yaml")
        if os.path.isfile(candidate):
            exp_cfg = OmegaConf.load(candidate)
            if "defaults" in exp_cfg:
                del exp_cfg["defaults"]
        else: print(f"[Config] File {candidate} not found. Using base config.")
    
    cfg = OmegaConf.merge(base_cfg, exp_cfg) if exp_cfg else base_cfg

    # Merge any dotlist CLI overrides (e.g. async.total_train_time=60)
    cli_args = [arg for arg in sys.argv[1:] if "=" in arg and not arg.startswith("--")]
    if cli_args:
        cli_cfg = OmegaConf.from_dotlist(cli_args)
        cfg = OmegaConf.merge(cfg, cli_cfg)

    return cfg

def prepare_run_directory(cfg, is_async: bool) -> Path:
    """Prepare output directory for the run."""
    output_root = Path(cfg.get("logging", {}).get("output_root", "outputs"))
    output_root.mkdir(parents=True, exist_ok=True)

    mode_suffix = "async" if is_async else "sync"

    run_name = generate_run_name(cfg, is_async)
    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    run_dir = output_root / f"{timestamp}_{run_name}_{mode_suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir

def main():
    print("=" * 60)
    print("AutoFL: Federated Learning Simulation")
    print("=" * 60)

    cfg = load_cfg()
    print("Configuration Loaded:\n" + OmegaConf.to_yaml(cfg))
    validate_config(cfg)
    
    is_async = cfg.get("async", {}).get("enabled", False)
    mode_suffix = "async" if is_async else "sync"

    cl_enabled = cfg.get("cl", {}).get("enabled", False)
    if cl_enabled:
        num_phases = cfg.get("cl", {}).get("num_experiences", 1)
        print(f"\n[Continual Learning] ENABLED: Operating in Phase-Wise FCL Mode ({num_phases})")
    else:
        print(f"\n[Continual Learning] DISABLED: Operating in standard Static FL mode. SINGULAR PHASE")

    # 1. Setup Environment
    run_dir = prepare_run_directory(cfg, is_async)
    init_runtime_recorder(cfg)
    atexit.register(flush_runtime_recorder)
    
    with open("temp_config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    # Using Ray for homogenous bottlenecks across sync and async
    ray_init_args = {
        "ignore_reinit_error": True,
        "include_dashboard": False
    }

    max_concurrency = cfg.client.get("max_concurrency")
    if max_concurrency is not None:
        total_cpus = max_concurrency * cfg.client.num_cpus
        total_gpus = max_concurrency * cfg.client.num_gpus
        ray_init_args["num_cpus"] = total_cpus
        ray_init_args["num_gpus"] = total_gpus
        print(f"\n[Ray] Manual bottleneck: Capping at {max_concurrency} concurrent vehicles.")
    else:
        print("\n[Ray] Unconstrained mode: Utilizing all available system hardware.")
    
    if not ray.is_initialized():
        ray.init(**ray_init_args)

    # 2. Hardware & Models
    if cfg.client.num_gpus > 0.0 and torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # 3. Load Data
    print(f"\n[System] Loading {cfg.dataset.workload} Dataset..")
    train_loaders, test_loaders, global_test_loaders, metadata = get_data_loaders(cfg, cfg.server.num_clients)

    cfg.dataset.num_classes = metadata["num_classes"] 
    cfg.dataset.in_channels = metadata["in_channels"]
    cfg.dataset.input_size = metadata["input_size"]

    print(f"[System] Auto-configured model inputs: {cfg.dataset.in_channels} channels, {cfg.dataset.num_classes} classes.")

    # Loading Models 
    model_fn = get_model_fn(cfg)    
    test_model = model_fn()
    print(f"[Model] Successfully initialized {cfg.model.name} for {cfg.dataset.num_classes} classes.")

    # Dynamically resolve context threshold using Algorithm 1 + Theoretical Formula
    resolve_context_threshold(cfg, test_model, global_test_loaders, device)
    del test_model

    # 4. Initialize WandB (after threshold resolution so run_name includes the resolved tau!)
    wandb_enabled = cfg.get("wb", {}).get("mode", "online") != "disabled"
    if wandb_enabled:
        run_name = generate_run_name(cfg, is_async)
        wandb.init(
            entity=cfg.get("wb", {}).get("entity", None),
            project=cfg.get("wb", {}).get("project", "autofl-async"),
            name=run_name,
            group=cfg.get("wb", {}).get("group", None),
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.get("wb", {}).get("mode", "online"),
        )
        print(f"[WandB] Initialized: {wandb.run.name}")
    else:
        print("[WandB] Disabled")

    # 5. Route to Runner

    if is_async:
        print("\n[Router] Laynching Asynchronous Simulation")
        async_cfg = get_async_config(cfg)
        results = run_async_simulation(
            cfg,
            async_cfg,
            model_fn,
            train_loaders,
            test_loaders,
            global_test_loaders,
            device,
            wandb_enabled
        )

    else:
       print("\n[Router] Launching Synchronous Simulation...") 
       results = run_sync_simulation(
           cfg=cfg,
           model_fn=model_fn,
           train_loaders=train_loaders,
           test_loaders=test_loaders,
           global_test_loaders=global_test_loaders,
           device=device,
           wandb_enabled=wandb_enabled
        )


    safe_results={
        "final_loss": float(results["final_loss"]),
        "final_accuracy": float(results["final_accuracy"]),
        "total_updates" : int(results["total_updates"]),
        "elapsed_time": float(results["elapsed_time"])
    }
    # Per-routing-mode results from the async evaluator (oracle / prototype)
    for key, value in results.items():
        if key.startswith("final_") and key not in safe_results and value is not None:
            safe_results[key] = float(value)
    if "eval_primary" in results:
        safe_results["eval_primary"] = str(results["eval_primary"])
    
    results_path = run_dir / f"{mode_suffix}_results.yaml"
    with open(results_path, "w") as f:
        OmegaConf.save(OmegaConf.create(safe_results), f)
        print(f"\\nResults saved to: {results_path}")

    flush_runtime_recorder()
    if ray.is_initialized():
        print("\n[Cleanup] Shutting down Ray cluster")
        ray.shutdown()
    if wandb_enabled:
        wandb.finish()
    if os.path.exists("temp_config.yaml"):
        os.remove("temp_config.yaml")

if __name__ == "__main__":
    main()
