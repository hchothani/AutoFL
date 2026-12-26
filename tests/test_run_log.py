"""Metric keys and run files (utils/run_log.py; definitions in METRICS.md)."""

import csv
import sys

import pytest

from utils.config import ConfigError, load_config
from utils.evaluation import CLTracker
from utils.run_log import RunLog, StdoutTee, eval_rows

RESULTS = {
    "oracle": (0.5, {"accuracy": 0.8, "phase_0_accuracy": 0.9, "phase_1_accuracy": 0.7}),
    "routed": (0.6, {"accuracy": 0.7, "phase_0_accuracy": 0.8, "phase_1_accuracy": 0.6,
                     "hit_rate": 1.0, "phase_0_hit_rate": 1.0, "contexts_used": 2.0,
                     "stat_mean": 1.1, "margin_mean": 40.0}),
}


def test_eval_rows_namespaces():
    trackers = {m: CLTracker(2) for m in RESULTS}
    row = eval_rows(RESULTS, "routed", trackers, 1, 2)
    assert row["eval/accuracy"] == 0.7 and row["eval/avg_seen_acc"] == 0.6   # headline = primary mode
    assert row["eval/oracle/accuracy"] == 0.8 and row["eval/routed/phase_1_accuracy"] == 0.6
    assert row["eval/routed/loss"] == 0.6 and not any("bwt" in k for k in row)   # bwt: accuracy matrix only
    assert row["routing/hit_rate"] == 1.0 and row["routing/phase_0_hit_rate"] == 1.0
    assert row["routing/contexts_used"] == 2.0 and row["routing/stat_mean"] == 1.1
    assert not any(k.startswith("eval/routed/") and "hit_rate" in k for k in row)
    assert not any("fwt" in k or k.startswith("async/") for k in row)
    # before any training: no continual-learning metrics
    first = eval_rows(RESULTS, "oracle", None, None, 2)
    assert first["eval/accuracy"] == 0.8 and "eval/avg_seen_acc" not in first and "eval/oracle/bwt" not in first


def test_run_log_writes_metrics_csv_with_every_key(tmp_path):
    log = RunLog(tmp_path, wandb_enabled=False)
    log.log({"eval/accuracy": 0.1}, step=0)
    log.log({"eval/accuracy": 0.5, "routing/hit_rate": 1.0}, step=1)
    rows = list(csv.DictReader(open(tmp_path / "metrics.csv")))
    assert [r["step"] for r in rows] == ["0", "1"]
    assert rows[0]["routing/hit_rate"] == "" and rows[1]["routing/hit_rate"] == "1.0"
    assert log.final({"eval/accuracy": 0.5}) == {"final/eval/accuracy": 0.5}
    # with the accuracy matrix, avg_seen_acc (equal to cl/<mode>/acc at the end) is not repeated
    out = log.final({"eval/avg_seen_acc": 0.7, "eval/routed/avg_seen_acc": 0.7, "cl/routed/acc": 0.7})
    assert out == {"final/cl/routed/acc": 0.7}


def test_old_mode_name_points_to_the_new_one():
    with pytest.raises(ConfigError, match="'prototype' was renamed to 'routed'"):
        load_config(None, None, ["eval.primary=prototype"])
    assert load_config(None, None, []).eval.primary == "routed"


def test_stdout_tee_keeps_output_from_before_the_file_exists(tmp_path):
    tee = StdoutTee(sys.__stdout__)
    tee.write("before\n")
    tee.attach(tmp_path / "stdout.log")
    tee.write("after\n")
    tee.flush()
    assert (tmp_path / "stdout.log").read_text() == "before\nafter\n"
