"""
utils/run_log.py
========================================================================================
One place that writes a run's metrics, so the async and sync runners log identical keys
(definitions: METRICS.md).

  RunLog.log(row, step)   one evaluation: W&B (if enabled) + a row of <run_dir>/metrics.csv
  RunLog.final(row)       final evaluation: W&B run summary under final/* (returned for results.yaml)
  RunLog.table(...)       a table, logged once at the end of the run
  eval_rows(...)          evaluator output -> eval/* and routing/* keys
  StdoutTee               copies stdout/stderr into <run_dir>/stdout.log
========================================================================================
"""

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# Keys of the routed evaluation that describe routing (logged as routing/<key>), not classification.
ROUTING_KEYS = ("hit_rate", "strict_hit_rate", "contexts_used", "stat_mean", "margin_mean")


def _is_routing_key(key: str) -> bool:
    return key in ROUTING_KEYS or (key.startswith("phase_") and key.endswith("_hit_rate"))


def eval_rows(results: Dict[str, tuple], primary: str, trackers: Optional[Dict[str, Any]],
              phase: Optional[int], num_phases: int) -> Dict[str, float]:
    """{mode: (loss, metrics)} -> flat keys.

    eval/accuracy, eval/avg_seen_acc        headline (the primary mode)
    eval/<mode>/{loss, accuracy, phase_<p>_accuracy, avg_seen_acc}
    routing/{hit_rate, strict_hit_rate, phase_<p>_hit_rate, contexts_used, stat_mean, margin_mean}  (routed)
    trackers/phase None (evaluation before any training): no avg_seen_acc.
    Backward transfer / forgetting: cl_rows (accuracy matrix at phase ends)."""
    row: Dict[str, float] = {}
    for mode, (loss, metrics) in results.items():
        metrics = dict(metrics)
        if trackers is not None and phase is not None:
            accs = [metrics[f"phase_{p}_accuracy"] for p in range(num_phases)]
            metrics.update(trackers[mode].update(phase, accs))
        row[f"eval/{mode}/loss"] = float(loss)
        for k, v in metrics.items():
            row[f"routing/{k}" if _is_routing_key(k) else f"eval/{mode}/{k}"] = float(v)
        if mode == primary:
            row["eval/accuracy"] = float(metrics["accuracy"])
            if "avg_seen_acc" in metrics:
                row["eval/avg_seen_acc"] = float(metrics["avg_seen_acc"])
    return row


def cl_rows(matrices: Dict[str, Any], phase: int, results: Dict[str, tuple], primary: str) -> Dict[str, float]:
    """Records the end of `phase` in each mode's accuracy matrix (utils/cl_metrics.py; columns =
    true contexts) -> cl/<mode>/{acc, bwt, forgetting}, plus the primary mode's as the headline
    cl/{acc, bwt, forgetting}. bwt and forgetting appear once a context trained earlier is evaluated."""
    row: Dict[str, float] = {"cl/phase_end": float(phase)}
    for mode, (_, metrics) in results.items():
        accs = [metrics[f"phase_{k}_accuracy"] for k in range(matrices[mode].num_contexts)]
        for key, v in matrices[mode].record(phase, accs).items():
            row[f"cl/{mode}/{key}"] = float(v)
            if mode == primary:
                row[f"cl/{key}"] = float(v)
    return row


class RunLog:
    def __init__(self, run_dir: Optional[Path], wandb_enabled: bool):
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.wandb_enabled = wandb_enabled
        self.rows: List[Dict[str, Any]] = []

    def log(self, row: Dict[str, Any], step: int) -> None:
        row = {"step": step, **row}
        self.rows.append(row)
        if self.wandb_enabled:
            import wandb
            wandb.log({k: v for k, v in row.items() if k != "step"}, step=step)
        self._write_csv()

    def final(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """final/* keys (W&B summary; returned for results.yaml). avg_seen_acc is left out when the
        accuracy matrix is present: at the end of the run it equals cl/<mode>/acc."""
        if any(k.startswith("cl/") for k in row):
            row = {k: v for k, v in row.items() if not k.endswith("avg_seen_acc")}
        out = {f"final/{k}": v for k, v in row.items()}
        if self.wandb_enabled:
            import wandb
            wandb.run.summary.update(out)
        return out

    def table(self, key: str, columns: Sequence[str], data: List[List[Any]]) -> None:
        if self.wandb_enabled and data:
            import wandb
            wandb.log({key: wandb.Table(columns=list(columns), data=data)})

    def _write_csv(self) -> None:
        if self.run_dir is None:
            return
        keys: List[str] = []
        for r in self.rows:
            keys += [k for k in r if k not in keys]
        keys = ["step"] + sorted(k for k in keys if k != "step")
        with open(self.run_dir / "metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)


def save_csv(path: Path, columns: Sequence[str], data: List[List[Any]]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(columns))
        writer.writerows(data)


class StdoutTee:
    """Writes to the original stream and to a file. Output before attach() is buffered and written
    to the file when it is attached, so the file holds the whole run."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer_text: List[str] = []
        self.file = None

    def write(self, text: str) -> int:
        self.stream.write(text)
        if self.file is not None:
            self.file.write(text)
        else:
            self.buffer_text.append(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        if self.file is not None:
            self.file.flush()

    def attach(self, path: Path) -> None:
        self.file = open(path, "a", buffering=1)
        self.file.write("".join(self.buffer_text))
        self.buffer_text = []

    def isatty(self) -> bool:
        return self.stream.isatty()

    def fileno(self) -> int:
        return self.stream.fileno()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def capture_output() -> List[StdoutTee]:
    """Replaces sys.stdout / sys.stderr with tees; attach them once the run directory exists."""
    tees = [StdoutTee(sys.stdout), StdoutTee(sys.stderr)]
    sys.stdout, sys.stderr = tees
    return tees
