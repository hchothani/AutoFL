# What a run records

This file explains every number a run produces: where it is stored, what it means, how it is
computed, and how to read it. Async and sync runs share one runner (`runners/simulation.py`), so
every key, file and evaluation below is the same in both modes (`utils/run_log.py`,
`utils/cl_metrics.py`).

**Words used throughout**
- **Phase:** one stage of the continual-learning stream (simulated as a class-incremental phase:
  e.g. CIFAR-10 split into 5 phases of 2 classes each). Phases come one after another; the RSU
  never sees phase labels.
- **Context:** what the RSU *thinks* is a distinct data distribution. It opens contexts by itself
  from vehicle signatures. Ideally there is exactly one context per phase.
- **Upload:** one vehicle finishing its job and sending its trained model back.
- **Test vehicle:** a chunk of `eval.vehicle_size` (200) test samples from one phase, treated like
  an arriving vehicle at evaluation time.
- **Clock seconds:** time on the run's clock (`asynchronous.clock`): simulated seconds by default.

## Phases and true contexts

A run is a stream of `scenario.num_phases` phases of equal duration. Each phase trains one **true
context**, given by `scenario.schedule` (default `[0, 1, ..., P-1]`: a new context every phase).
A recurring scenario repeats one, e.g. `[0, 1, 2, 0, 1]`: three true contexts over five phases.
`scenario.type` says what a true context is: a disjoint group of classes (`class_il`) or all
classes under one driving condition (`domain_il`: clear, night, fog, rain, blur).

Every key below that says "phase j's test data" or "per phase" means **true context j**: each true
context has one test set, and a recurring context is evaluated on the same test set every time.
With the default schedule, true context j is phase j and nothing below changes. The RSU never sees
true contexts; they are used only for scoring.

## Where a run is stored

| Where | What |
|---|---|
| `outputs/<dd-mm-YYYY_HH-MM-SS>_<run-name>_<mode>/` | One folder per run (gitignored). The run name lists the experiment's main settings, `wall` if the wall clock was used, and any presets. |
| `.../config.yaml` | The fully resolved configuration: every setting, plus `runtime.*` (dataset shape, presets applied, git commit, and whether the working tree had uncommitted changes). Enough to reproduce the run. |
| `.../stdout.log` | Everything the run printed, from the first line. |
| `.../metrics.csv` | One row per evaluation (`step` 0 = before any training; the last row is the final evaluation), one column per key below. Rewritten after every evaluation, so it is usable while a run is going. |
| `.../results.yaml` | The final evaluation: every key below prefixed with `final/`. |
| `.../accuracy_matrix.csv` | The accuracy matrix of every evaluation mode (see "Continual learning"). Columns `mode`, `after_phase`, `phase_0` ... `phase_<K-1>`, one per true context. |
| `.../context_phase_assignments.csv` | Training uploads per context (rows) and phase (columns). |
| `.../routing_test_vehicles.csv` | routed evaluation, final state. One row per test vehicle: `phase`, `vehicle`, `size` (samples), `routed` (context it was sent to), `hit`, `strict_hit` (see "Routing"; -1 = phase not trained yet), `stat` (t² or cosine distance to the routed context), `margin` (gap to the runner-up), `accuracy`. |
| `.../upload_log.csv` | One row per training upload (vehicles with no data have none), in the order applied: `upload` (count), `sim_time` (clock seconds), `wall_time` (real seconds, evaluation excluded), `vehicle`, `phase`, `true_context`, `context`, `stat` (to the nearest existing context at arrival; empty for the very first), `opened_new`, `staleness_base`, `staleness_adapter`, `job_s` (the job's duration in the system model). Sync: a round's uploads share its end time and have staleness 0. |
| `.../system.json` | The system model of the run: the measured per-sample cost profile, `system.*` settings, each vehicle's slowdown factor, payload bytes. |
| `wandb/run-<date>-<id>/` | W&B's local copy of the run (gitignored). Kept even when offline (`wb.mode=offline`, sync later with `wandb sync`). |
| W&B `<wb.entity>/<wb.project>`, group `wb.group` | The same keys as `metrics.csv` (x-axis: `step` = evaluation index; use `train/sim_time` as x-axis for time plots); `final/*` in the run summary; three tables logged once at the end: `context/assignments`, `routing/test_vehicles`, `cl/accuracy_matrix`. |

## When evaluations happen

- **Async:** every `asynchronous.eval_every` clock seconds, **plus** exactly at the end of every
  phase (in the simulated clock: the instant before the next phase starts; in the wall clock: the
  first moment after the boundary is crossed). The last phase ends with the run, so the final
  evaluation is the end of the last phase. Evaluation time is never charged to training.
- **Sync:** at the same clock times as async (every `asynchronous.eval_every` seconds and every
  phase end), on the simulated clock. The state only changes when a round ends, so an evaluation
  due during a round sees the state before that round.
- Every evaluation uses each phase's full test set.

## Evaluation modes (`<mode>` in the keys below)

The method has one model per context (shared base + that context's adapter), so "evaluate the
model" first needs an answer to *which context's model handles this test data?*

- **`routed`** (the headline, deployment-faithful). Each phase's test set is cut into test vehicles
  of 200 samples. Each test vehicle is treated exactly like an arriving vehicle: its signature is
  computed, the RSU picks the nearest context, and the vehicle is scored with that one context's
  model. Labels are only used afterwards, to score. This is what a deployed RSU would achieve.
- **`oracle`** (an upper bound, *not deployable*). Phase p's test set is scored with the context(s)
  that phase p's *training* uploads went to. This uses the true phase of the test data, which a real
  RSU never knows. If a phase's uploads went to several contexts, their predictions are combined
  (`eval.oracle_ensemble`: `l2` = average of L2-normalised logits).
- **`global`** (methods with a single model, e.g. FedAvg). No choice to make: the one model.

**How to read routed vs oracle:** if both are equal, routing loses nothing. If routed is lower,
either routing sent test vehicles to the wrong context (see `routing/*`), or the right phase is
spread over several small contexts and a single one of them is weaker than their ensemble.

Before predicting, every test vehicle (and the oracle evaluation) re-estimates BatchNorm statistics
on its own unlabelled data when `client.bn_recalibration=arrival`, as a training vehicle does
(both modes, every method).

## Classification: `eval/*` (every evaluation)

| Key | Meaning and how it is computed |
|---|---|
| `eval/accuracy` | **The headline number.** `eval/<primary>/accuracy` of the primary mode (`eval.primary`, default `routed`; `global` for single-model methods). The one key every method has, so methods are compared on it. |
| `eval/avg_seen_acc` | `eval/<primary>/avg_seen_acc`. |
| `eval/<mode>/accuracy` | Correct predictions / test samples, **all phases pooled**, including phases not trained yet. Example: 5 phases of equal size; after phase 1 the model knows phases 0–1 perfectly and guesses wrong elsewhere → 0.40. So early in a run this is low by construction; it reaches its meaning at the end of the run. |
| `eval/<mode>/phase_<p>_accuracy` | The same, on phase p's test data only. |
| `eval/<mode>/avg_seen_acc` | Mean of `phase_<p>_accuracy` over the phases trained so far (unweighted). In the example above: (1.0 + 1.0) / 2 = 1.00. The curve to watch *during* a run: it ignores phases the model could not have learned yet. |
| `eval/<mode>/loss` | Cross-entropy on the test data: per phase, then averaged over phases. |

## Continual learning: `cl/*` (at phase ends only)

These come from the **accuracy matrix** R, filled in at the end of every phase:

R[i][j] = accuracy on phase j's test data, evaluated at the end of phase i.

Example (5 phases, routed mode; rows = end of phase i, columns = test data of phase j):

|  | phase 0 | phase 1 | phase 2 | phase 3 | phase 4 |
|---|---|---|---|---|---|
| after phase 0 | **0.95** | 0.00 | 0.00 | 0.00 | 0.00 |
| after phase 1 | 0.90 | **0.93** | 0.00 | 0.00 | 0.00 |
| after phase 2 | 0.88 | 0.91 | **0.94** | 0.00 | 0.00 |
| ... | | | | | |

The diagonal R[i][i] is how well a phase was learned right after learning it; the column below it
shows what happens to that phase afterwards. The upper triangle (phases not learned yet) is
recorded but unused.

| Key | Meaning and how it is computed |
|---|---|
| `cl/phase_end` | Which phase just ended (i). Present only in rows that are phase ends. |
| `cl/<mode>/acc` | **Average accuracy (ACC)** after phase i: mean of R[i][0..i], the phases learned so far. Example after phase 1: (0.90 + 0.93) / 2 = 0.915. At the end of the run this is the standard continual-learning headline. Equals `avg_seen_acc` at the same moment. |
| `cl/<mode>/bwt` | **Backward transfer (BWT)** after phase i: mean over earlier phases j < i of (R[i][j] − R[j][j]): how much each earlier phase changed since it was learned. (Recurring schedule: over the true contexts trained before, except the one phase i trains, using the row of the last phase that trained it.) **Negative = forgetting**, 0 = no change, positive = later learning helped earlier phases. Example after phase 2: ((0.88 − 0.95) + (0.91 − 0.93)) / 2 = −0.045. Definition: Lopez-Paz & Ranzato (GEM, 2017). Present from the end of phase 1 on. |
| `cl/<mode>/forgetting` | **Average forgetting** after phase i: mean over earlier phases j < i of (best accuracy phase j ever had at an earlier phase end − its accuracy now). **Lower is better**; 0 = nothing lost. It can be slightly negative when every earlier phase is now better than at any earlier phase end (the method keeps improving old phases). Differs from BWT in using the *best* earlier value, not the value right after learning, so a phase that improved later and then dropped still counts as forgotten. Example after phase 2: phase 0 best 0.95 → now 0.88 (0.07), phase 1 best 0.93 → now 0.91 (0.02), mean 0.045. Definition: Chaudhry et al. (2018). (Recurring schedule: the best value is taken from the first phase that trained the context on; the context phase i trains is left out.) |
| `cl/acc`, `cl/bwt`, `cl/forgetting` | The primary mode's values (the headline). |

`final/cl/*` are these at the end of the last phase, i.e. of the run: the numbers to report.

**Recurring schedules.** Rows are still phase ends, columns are true contexts. Example `[0, 1, 0]`:
after phase 2, ACC is the mean over contexts 0 and 1; BWT and forgetting judge only context 1
(context 0 was just retrained, so "how much was lost" does not apply to it yet).

Why at phase ends only: BWT and forgetting compare "right after learning" with "later". Measured at
arbitrary evaluation times (the old provisional BWT), "right after learning" was whatever evaluation
happened to fall inside the phase, which made the number depend on the evaluation interval.

## Routing: `routing/*` (routed mode, every evaluation)

These say whether the RSU sent test vehicles to the right context, independently of how good the
predictions were. Only phases the RSU has already trained on are scored.

| Key | Meaning and how it is computed |
|---|---|
| `routing/hit_rate` | Share of test vehicles sent to **any** context that their phase's training uploads went to. Lenient: if a context received uploads from every phase (a "catch-all"), sending everything there scores 1.0. |
| `routing/strict_hit_rate` | Share of test vehicles sent to **the** context holding the most of their phase's training uploads (the phase's dominant context; lowest id on ties). Strict: the catch-all case above scores low. With niid over-splitting (a phase spread over several contexts) a test vehicle routed to a smaller split counts as a miss here but a hit in `hit_rate`. |
| `routing/phase_<p>_hit_rate` | `hit_rate` for phase p only. |
| `routing/contexts_used` | Number of distinct contexts the test vehicles were sent to. Ideally equals the number of phases trained. |
| `routing/stat_mean` | Mean statistic between a test vehicle and the context it was sent to. With the t² rule, about 1 means "same distribution"; values above `context.k` (4) would have opened a new context for a training vehicle. In the label-aware mode test vehicles are routed by the mixture score instead (squared distance in standard deviations between the test vehicle's mean and the best mixture of the context's class means; about 0 for its own context), so `stat_mean` is on that scale and is not comparable with the training-side t². |
| `routing/margin_mean` | Mean gap between the runner-up context's statistic and the chosen one's. Large = clear-cut decisions; near 0 = the RSU was choosing between near-identical contexts. |

**Reading hit vs strict hit:**
- Both 1.0: routing is right.
- `hit_rate` 1.0, `strict_hit_rate` low: contexts are mixed (catch-all, as with `trained_signature`)
  or phases are split. Check `context/purity` and `context/per_phase_mean` to tell which.
- Both low: routing is wrong.

## Context quality: `context/*` (every evaluation)

Computed from the context × true-context table of training uploads (`context_phase_assignments.csv`;
its columns are true contexts). "Phase" below means true context. Labels are used only here, for
scoring; the RSU never sees them.

| Key | Meaning and how it is computed |
|---|---|
| `context/total` | Contexts the RSU has opened so far. Ideal: one per phase trained. |
| `context/purity` | For each context take the uploads of its most common phase; sum over contexts; divide by all uploads. **1.0 = every context contains a single phase.** Example: one catch-all context holding 10 uploads from each of 3 phases → 10/30 = 0.33. Purity does not punish splitting: 3 phases each split into 2 pure contexts still scores 1.0. |
| `context/per_phase_mean` | For each phase, the number of contexts its uploads went to; averaged over phases. **1.0 = no splitting.** Example: each phase split over 2 contexts → 2.0. This is the niid over-splitting measure (step 7b). |
| `context/nmi` | Normalised mutual information between "which context an upload went to" and "which phase it came from" (0 to 1; arithmetic-mean normalisation, as scikit-learn's default). Punishes both mixing and splitting. **1.0 = contexts and phases match one to one.** 0 = the context says nothing about the phase (e.g. a single catch-all context). Splitting each phase in two gives a value in between (3 phases each split in 2: 0.76). |
| `context/merges` | Label-aware mode only (`context.label_aware.enabled`): contexts merged into another so far by the periodic consolidation. `context/total` counts the contexts still held (opened minus merged). |
| `context/reuse_rate` | Recurring schedules only (absent until a true context returns). Over training uploads of a true context in a later visit: the share that went to a context that already held that true context's uploads from an earlier phase. **1.0 = every returning condition was recognised and sent back to its own adapter;** 0 = the RSU opened new contexts for it (forgot it existed). Example `[0, 1, 0]`: 20 uploads in phase 2, 18 to context 0 (which held phase 0) and 2 to a new context → 0.9. |
| `context/upload_stat_merged_mean` | Mean statistic of training uploads that joined an existing context (t²: around 1 expected). |
| `context/upload_stat_opened_mean` | Mean statistic, to the nearest existing context, of training uploads that opened a new one (t²: well above `context.k`, e.g. 40–150, expected for a real new phase; values just above k suggest a spurious split). |

**Reading them together:** purity 1 and per-phase 1 → perfect. Purity 1, per-phase > 1 →
over-splitting (niid). Purity < 1 → contexts mix phases (the dangerous case: an adapter is shared
by distributions it should keep apart).

## Communication: `comm/*` (every evaluation)

From the system model (step 5): real payload sizes, counted when sent.

| Key | Meaning |
|---|---|
| `comm/bytes_down` | Bytes sent to vehicles so far: one model (shared base + adapter) per dispatched job with data. A vehicle with no data in its phase downloads nothing. |
| `comm/bytes_up` | Bytes received so far: one trained model per applied upload, plus its signature (672 B; label-aware mode: plus 676 B per reported class). A vehicle with no data sends only a 4-byte "no data" report. |
| `comm/mb_per_upload` | (bytes_down + bytes_up) / uploads, in MB. The cost of one useful update. ResNet-18 ≈ 92 MB (46 MB each way, the whole model, because the base is trained too). Jobs still in flight at the end were downloaded but never uploaded, which raises it slightly. |

## Training: `train/*` (every evaluation)

| Key | Meaning |
|---|---|
| `train/loss` | Mean local training loss of the vehicles that uploaded since the last evaluation. Low = vehicles fit their own data; says nothing about the shared model. |
| `train/uploads` | Uploads applied so far (updates to the model). Jobs of vehicles with no data are not uploads. |
| `train/empty_jobs` | Jobs of vehicles that held no data in their phase (extreme non-iid: small α, many vehicles). Each takes only the time of a 4-byte report and changes nothing; 0 in most settings. |
| `train/sim_time` | Clock seconds of training so far: simulated seconds (`clock=simulated`), or real seconds × `system.compute_scale` (`clock=wall`). Sync: each round lasts as long as its slowest vehicle's job (the next round starts then). Use it as the x-axis to compare methods in time. |
| `train/wall_time` | Real seconds of training so far (evaluation excluded). Machine- and load-dependent; for reference only. |
| `train/staleness_base_mean` | Mean staleness of the uploads since the last evaluation for the shared base. With `asynchronous.staleness=versions`: how many base updates happened between the vehicle receiving its model and its upload arriving. With 5 vehicles in flight it settles near 4. Feeds the FedAsync weight (staleness + 1)^-0.5. |
| `train/staleness_adapter_mean` | The same for the adapter the upload was mixed into: updates **to that context's adapter** since dispatch. Lower than base staleness when several contexts are active, because other contexts' uploads do not touch it. |
| `train/phase` | The newest phase a vehicle has been dispatched in. |
| `eval/time_s` | How long this evaluation took in real seconds (not charged to training). |

## Final evaluation: `final/*`

After training ends, the RSU's final state is evaluated once more; this is also the end of the last
phase, so it adds the last row of the accuracy matrix (and the last row of `metrics.csv`). Every key
above is stored with a `final/` prefix in `results.yaml` and in the W&B run summary (e.g.
`final/eval/accuracy`, `final/cl/acc`), except `avg_seen_acc`: at the end of a run it is exactly
`cl/<mode>/acc`, so only the latter is kept.
Finals also carry `train/staleness_{base,adapter}_{mean,max}` over the whole run (always 0 in sync).

## Keys that repeat another on purpose

Checked 2026-12-26 by recomputing every value from the raw run files (all matched). These keys
carry the same number as another key, deliberately:

| Key | Equals | Why it exists |
|---|---|---|
| `eval/accuracy`, `eval/avg_seen_acc`, `cl/{acc,bwt,forgetting}` | the primary mode's `eval/<mode>/...`, `cl/<mode>/...` | One key name shared by every method (routed for ours, global for FedAvg), so methods are compared on the same key. |
| `eval/<mode>/avg_seen_acc` at a phase end | `cl/<mode>/acc` of that row | Between phase ends it is the only "phases learned so far" curve; not repeated in `final/*`. |
| `eval/oracle/*` | `eval/routed/*` when every phase has one context and routing is perfect (e.g. iid) | Different whenever routing errs or a phase is split; the gap is the point. |
| `comm/mb_per_upload` | (`comm/bytes_down` + `comm/bytes_up`) / `train/uploads` | Convenience: the cost of one update. |

Close but not the same: `eval/<mode>/accuracy` (all test images pooled) and `cl/<mode>/acc` (mean
over phases) are equal at the end of a run only when every phase has the same number of test images
(CIFAR class-incremental). They differ on datasets with unequal classes (GTSRB, SVHN).

**What to report in the paper:** `final/eval/accuracy` (pooled routed accuracy),
`final/cl/acc`, `final/cl/bwt`, `final/cl/forgetting` (routed), the oracle counterparts as an
upper bound, `final/context/{purity,per_phase_mean,nmi}` and `final/routing/strict_hit_rate`
for context quality, and `final/comm/*` with `train/sim_time` for cost.
