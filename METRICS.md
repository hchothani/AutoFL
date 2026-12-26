# What a run records

Every key below is identical in the async and sync runners (`utils/run_log.py`).

## Where a run is stored

| Where | What |
|---|---|
| `outputs/<dd-mm-YYYY_HH-MM-SS>_<run-name>_<mode>/` | One folder per run (gitignored). The run name lists the experiment's main settings and any presets. |
| `.../config.yaml` | The fully resolved configuration: every setting, plus `runtime.*` (dataset shape, presets applied, git commit, and whether the working tree had uncommitted changes). Enough to reproduce the run. |
| `.../stdout.log` | Everything the run printed, from the first line. |
| `.../metrics.csv` | One row per evaluation (`step` 0 = before any training), one column per key below. Rewritten after every evaluation, so it is usable while a run is going. |
| `.../results.yaml` | The final evaluation: every key below prefixed with `final/`. |
| `.../context_phase_assignments.csv` | Async only. Training uploads per context (rows) and phase (columns). |
| `.../routing_test_vehicles.csv` | Async only, routed evaluation, final state. One row per test vehicle: `phase`, `vehicle`, `size` (samples), `routed` (context), `hit` (1 = routed to a context its phase was trained into, 0 = not, -1 = phase not trained yet), `stat` (t² or cosine distance to the routed context), `margin` (gap to the runner-up), `accuracy`. |
| `.../upload_log.csv` | Async only. One row per training upload, in the order applied: `upload` (count), `sim_time` (clock seconds), `wall_time` (real seconds, evaluation excluded), `vehicle`, `phase`, `context`, `stat` (to the nearest existing context at arrival; empty for the very first), `opened_new`, `staleness_base`, `staleness_adapter` (unit: `asynchronous.staleness`), `job_s` (the job's duration in the system model). |
| `.../system.json` | Async only. The system model of the run: the measured per-sample cost profile, `system.*` settings, each vehicle's slowdown factor, payload bytes. |
| `wandb/run-<date>-<id>/` | W&B's local copy of the run (gitignored). Kept even when offline (`wb.mode=offline`, sync later with `wandb sync`). |
| W&B `<wb.entity>/<wb.project>`, group `wb.group` | The same keys as `metrics.csv` (x-axis: `step` = evaluation index); `final/*` in the run summary; two tables logged once at the end: `context/assignments` and `routing/test_vehicles`. |

## Keys logged at every evaluation

Evaluations run every `asynchronous.eval_every` seconds on the run's clock (async; simulated
seconds by default, `asynchronous.clock`; evaluation time is never charged to training) or after
every round (sync). Test data: each phase's test set.

### Classification: `eval/*`
| Key | Meaning |
|---|---|
| `eval/accuracy` | **Headline.** Accuracy over all phases' test data with the primary mode (`eval.primary`, default `routed`); for single-model methods (sync FedAvg), that model. The one key every method shares. |
| `eval/avg_seen_acc` | Headline mode, mean of the per-phase accuracies over the phases trained so far. |
| `eval/<mode>/accuracy` | Correct predictions / test samples, all phases pooled. |
| `eval/<mode>/phase_<p>_accuracy` | The same on phase p's test data only. |
| `eval/<mode>/loss` | Cross-entropy, averaged per phase, then over phases. |
| `eval/<mode>/avg_seen_acc` | Mean of `phase_<p>_accuracy` over the phases trained so far. |
| `eval/<mode>/bwt` | **Provisional** (replaced by an accuracy matrix in roadmap step 6): mean over past phases of (accuracy now - best accuracy seen while that phase was current). Unreliable when evaluations are about as far apart as a phase is long. |

`<mode>`:
- `routed`: deployment-faithful. Each phase's test set is cut into unlabeled test vehicles of
  `eval.vehicle_size` samples; each is routed exactly like an arriving vehicle and scored with that
  one context.
- `oracle`: upper bound. Phase p's test set uses the context(s) phase p was trained into (needs the
  true phase); several are combined per `eval.oracle_ensemble`.
- `global`: the single model of methods without contexts (sync FedAvg).

Before predicting, every test vehicle (and every oracle evaluation) re-estimates BatchNorm statistics
on its own unlabeled data when `client.bn_recalibration=arrival`. The sync runner's central
evaluation does not do this yet (roadmap step 8).

### Routing: `routing/*` (routed mode only)
These say whether the RSU picked the right adapter, independent of predictions.

| Key | Meaning |
|---|---|
| `routing/hit_rate` | Share of test vehicles routed to a context their phase was trained into. Only phases the RSU has trained on count. |
| `routing/phase_<p>_hit_rate` | The same for phase p (appears once phase p has been trained). |
| `routing/contexts_used` | Distinct contexts the test vehicles were routed to. |
| `routing/stat_mean` | Mean statistic between a test vehicle and the context it was routed to (t²: about 1 means "same distribution"; compare with `context.k`). |
| `routing/margin_mean` | Mean gap between the best and the runner-up context's statistic (large = confident). |

If `routing/hit_rate` is 1 but routed accuracy is below oracle accuracy, the loss comes from the
routed context itself (e.g. a phase split into small contexts), not from routing.

### Contexts: `context/*`
| Key | Meaning |
|---|---|
| `context/total` | Contexts the RSU has opened so far. |
| `context/upload_stat_merged_mean` | Mean statistic of training uploads that joined an existing context. |
| `context/upload_stat_opened_mean` | Mean statistic (to the nearest context) of training uploads that opened a new one. |

### Training: `train/*`
| Key | Meaning |
|---|---|
| `train/loss` | Mean local training loss of the vehicles that uploaded since the last evaluation (sync: the last round, weighted by samples). |
| `train/uploads` | Uploads applied so far. |
| `train/sim_time` | Clock seconds of training so far: simulated seconds (`clock=simulated`), or real seconds x `system.compute_scale` (`clock=wall`). Sync: simulated time, each round as long as its slowest vehicle's job. The x-axis for time comparisons. |
| `train/wall_time` | Real seconds of training so far (evaluation excluded). For reference only: depends on the machine and its load. |
| `train/staleness_base_mean` | Async: mean staleness of the uploads since the last evaluation, for the shared base (`asynchronous.staleness=versions`: base updates between the vehicle's dispatch and its upload). |
| `train/staleness_adapter_mean` | The same for the adapter the upload was mixed into (updates of that context's adapter). |
| `comm/bytes_down` | Bytes sent to vehicles so far (model downloads). |
| `comm/bytes_up` | Bytes received from vehicles so far (model uploads + signatures). |
| `train/phase` | The phase the simulation is in. |
| `train/round` | Sync only: the round. |
| `eval/time_s` | Async only: how long this evaluation took. |

## Final evaluation: `final/*`
After training ends the RSU's final state is evaluated once more. Every key above is stored with a
`final/` prefix in `results.yaml` and in the W&B run summary (e.g. `final/eval/accuracy`). The sync
runner's final evaluation is its last round's. Async finals also carry `train/staleness_{base,adapter}_{mean,max}`
over the whole run.
