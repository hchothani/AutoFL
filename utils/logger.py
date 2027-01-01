# utils/logger.py

from omegaconf import DictConfig, OmegaConf

# Short labels for boolean flags in run names: key -> (label when true, label when false)
_BOOL_LABELS = {
    "context.prototype.compression.enabled": ("comp", "no_comp"),
    "adapters.lora.enabled": ("lora", "no_lora"),
    "aggregation.staleness.enabled": ("stale", "no_stale"),
    "aggregation.sample_weighting": ("sw", "no_sw"),
    "deterministic": ("det", "nondet"),
    "context.enabled": ("ctx", "no_ctx"),
    "adapters.enabled": ("adapt", "no_adapt"),
    "context.prototype.normalize": ("pnorm", "no_pnorm"),
}


def generate_run_name(cfg: DictConfig) -> str:
    """Builds a run name from the keys listed in wb.run_name_keys (does not modify cfg)."""
    parts = []
    for key in cfg.wb.run_name_keys:
        val = OmegaConf.select(cfg, key)
        if val is None:
            continue
        if isinstance(val, bool):
            on, off = _BOOL_LABELS.get(key, (key.split(".")[-2] if key.endswith(".enabled") else key.split(".")[-1],) * 2)
            if key not in _BOOL_LABELS:
                off = f"no_{on}"
            parts.append(on if val else off)
        elif key == "context.threshold":
            if OmegaConf.select(cfg, "context.rule") == "t2":
                parts.append(f"t2_k{cfg.context.k:g}")
            else:
                parts.append(f"tau_{val}")
            if OmegaConf.select(cfg, "context.signature") == "trained":
                parts.append("sig_trained")
        elif key == "scenario.num_vehicles":
            parts.append(f"{val}v")
        elif key == "scenario.num_phases":
            parts.append(f"{val}ph")
            # Non-default scenarios always show (step 7): type, recurring schedule, class order
            scen = cfg.scenario
            if scen.type == "domain_il":
                parts.append("dil_sev" + str(scen.severity))
            if scen.schedule is not None and list(scen.schedule) != list(range(val)):
                parts.append("sched" + "".join(str(c) for c in scen.schedule))
            if scen.class_order == "shuffled" and scen.type == "class_il":
                parts.append("shuf")
        elif key == "seed":
            parts.append(f"s{val}")
        else:
            parts.append(str(val))
    # Label-aware context identification (off by default) always shows when on
    if OmegaConf.select(cfg, "context.label_aware.enabled"):
        parts.append("labelaware")
    # Pre-diagnostic async sample weighting (share of the whole phase) always shows
    if OmegaConf.select(cfg, "mode") == "async" and OmegaConf.select(cfg, "aggregation.sample_weight_norm") == "phase_total":
        parts.append("sw_phase_total")
    # Non-default clock (simulated is the default) always shows
    if OmegaConf.select(cfg, "mode") == "async" and OmegaConf.select(cfg, "asynchronous.clock") == "wall":
        parts.append("wall")
    # Presets (method ablations) always show, so runs of one experiment never share a name
    presets = OmegaConf.select(cfg, "runtime.presets") or []
    if presets:
        parts.append("pre_" + "+".join(presets))
    return "-".join(parts)
