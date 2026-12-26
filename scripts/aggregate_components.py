"""Summarise the component check (scripts/check_components.sh): full vs no_context vs no_lora.

For every (dataset, scenario, budget): mean +- std over seeds of the final routed metrics, and the
per-seed difference full - ablation with the pre-registered decision rule:
    WIN   full ahead by >= 2 points of final ACC on every seed
    LOSS  full behind by >= 2 points on every seed
    TIE   otherwise
Usage: python scripts/aggregate_components.py [group] [outputs_dir]
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

GROUP = sys.argv[1] if len(sys.argv) > 1 else "component_check"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "outputs")
MARGIN = 0.02
KEYS = [("acc", "final/cl/acc"), ("bwt", "final/cl/bwt"), ("forget", "final/cl/forgetting"),
        ("oracle", "final/cl/oracle/acc"), ("uploads", "final/train/uploads"),
        ("contexts", "final/context/total")]


def scenario(cfg):
    s = cfg["scenario"]
    sched = s.get("schedule")
    recurring = " recurring" if sched and len(set(sched)) < len(sched) else ""
    if s.get("type", "class_il") == "domain_il":
        label = f"domain sev{s['severity']}{recurring}"
    else:
        label = "class-IL" + recurring + (" shuffled" if s.get("class_order") == "shuffled" else "")
    return cfg["model"]["name"], s["workload"], label, s["num_vehicles"], cfg["asynchronous"]["budget"]


runs = defaultdict(dict)        # (model, workload, scenario, vehicles, budget) -> {(preset, seed): results}
for d in sorted(OUT.iterdir()):
    try:
        cfg = yaml.safe_load(open(d / "config.yaml"))
        res = yaml.safe_load(open(d / "results.yaml"))
    except (FileNotFoundError, NotADirectoryError):
        continue
    if (cfg.get("wb") or {}).get("group") != GROUP:
        continue
    presets = (cfg.get("runtime") or {}).get("presets") or ["?"]
    runs[scenario(cfg)][("+".join(presets), cfg["seed"])] = res

lines = [f"# Component check ({GROUP})", ""]
for key in sorted(runs):
    r = runs[key]
    model, wl, scen, nv, budget = key
    lines.append(f"## {model}, {wl}, {scen}, {nv} vehicles, {budget:g} s")
    lines.append("")
    lines.append("| preset | seeds | " + " | ".join(k for k, _ in KEYS) + " |")
    lines.append("|---|---|" + "---|" * len(KEYS))
    presets = sorted({p for p, _ in r}, key=lambda p: ["full", "no_context", "no_lora"].index(p)
                     if p in ("full", "no_context", "no_lora") else 9)
    for p in presets:
        seeds = sorted(s for q, s in r if q == p)
        cells = []
        for _, k in KEYS:
            v = [r[(p, s)][k] for s in seeds if r[(p, s)].get(k) is not None]
            cells.append("-" if not v else (f"{np.mean(v):.3f} ± {np.std(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"))
        lines.append(f"| {p} | {len(seeds)} | " + " | ".join(cells) + " |")
    lines.append("")
    for abl in ("no_context", "no_lora"):
        seeds = sorted(s for q, s in r if q == abl and ("full", s) in r)
        if not seeds:
            continue
        diff = [r[("full", s)]["final/cl/acc"] - r[(abl, s)]["final/cl/acc"] for s in seeds]
        verdict = ("WIN" if all(x >= MARGIN for x in diff) else
                   "LOSS" if all(x <= -MARGIN for x in diff) else "TIE")
        lines.append(f"- full − {abl}: " + ", ".join(f"s{s} {x:+.3f}" for s, x in zip(seeds, diff))
                     + f" → mean {np.mean(diff):+.3f}: **{verdict}**" + (" (1 seed)" if len(seeds) == 1 else ""))
    lines.append("")

print("\n".join(lines))
