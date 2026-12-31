# AutoFL: decision log and paper notes

A running record of every design decision: what we chose, what we rejected, and the result or
reasoning behind it. It also collects weaknesses we found in the literature and things the paper
must state, such as assumptions and limitations. Kept up to date step by step. Open questions live
in AGENDA.md; this file records what has been decided.

Format of each decision: **Decision**, then **Rejected** (alternatives and why not), **Evidence**
(results or reasoning), **Paper** (what to write or cite), and the commit.

Citations marked *(verify)* still have to be checked against the papers before they go into the
manuscript.

---

## 0. Problem and framing

- **Setting.** One road-side unit (RSU) runs asynchronous federated continual learning. Vehicles are
  transient and stateless: a vehicle arrives, receives a model, trains on its local data, uploads,
  and leaves. The RSU keeps no per-vehicle state beyond the job in flight.
- **Method (the novel framework, taken as a whole).** A shared base model plus one LoRA adapter per
  context; the adapter part also holds the head and BatchNorm. Contexts are identified from the
  vehicle's data signature on arrival. The base is mixed slowly and the adapters quickly.
- **Simulation of contexts.** Contexts are simulated as class-incremental phases for now; domain
  shifts and recurring contexts come in step 7.
- **Role of the ablation flags.** The flags do not offer alternatives to the method. They show that
  each part of the method is necessary.

---

## Step 1: Housekeeping and reproducibility

**Decision: a typed configuration schema; old keys are rejected with a pointer to their
replacement.** (0c0cc84)
- Rejected: silently accepting old keys or mapping them automatically. A silently ignored key
  produces a run that differs from the one intended, with nothing to show for it.
- Evidence: several old keys were never read by the code (`async.server_artificial_delay`,
  `lora.target_modules`, ...). Under the old layout, runs that set them were mislabelled.

**Decision: global seeding; the sync initial model is seeded on the server; sync uploads are
aggregated in vehicle-id order.** (0c0cc84, 45ae87c, bb4fc89)
- Evidence: before this, two runs with the same seed differed. Flower took the initial parameters
  from a random, unseeded client. Uploads were summed in completion order, and floating-point
  addition is not associative.
- Paper: report seeds, and note that reproducibility requires these fixes.

**Decision: dead code moved to `legacy/` and duplicates removed.** (5f926b0) It is deleted for good
in step 12.

## Step 2: The method split into `core/` components without changing behaviour

**Decision:** `core/` holds the server, context bank, adapter bank, aggregation, scheduler and
training. The runners only orchestrate. (315c12e)
- Evidence: `tests/test_core_equivalence.py` replays recorded upload sequences through the legacy
  RSU and the new core and checks the results are bit-identical.
- Why: every later ablation flag is a switch inside one component. That is only credible if the
  default path is provably unchanged.

## Evaluation (built during steps 1–3, cleaned up in the metrics cleanup)

**Decision: the headline metric is *routed* evaluation.** Test vehicles of 200 samples are routed
by their own signature to one context, exactly as a deployed RSU would. *Oracle* evaluation, which
uses the true phase-to-context mapping, is reported as an upper bound. (d4f5112, 04dd109)
- Rejected: oracle or task-aware evaluation as the headline. It needs phase labels at test time,
  which a real RSU does not have.
- Paper (literature issue): much continual-learning work evaluates with the task identity known.
  Our headline is task-free and deployment-faithful. State the oracle number only as an upper bound,
  and report the routed–oracle gap.

**Decision: an oracle phase that spans several contexts is evaluated as an ensemble of
L2-normalised logits (`eval.oracle_ensemble=l2`).** The alternatives `raw` and `top` remain as
flags.

**Decision: BN re-estimation is applied to test vehicles too.** Each 200-sample test chunk
re-estimates BatchNorm statistics before prediction, mirroring the training vehicles.
- Fairness obligation: every baseline must get the same treatment (AGENDA 9; steps 8 and 11).

**Known weaknesses, kept open:**
- BWT uses the best accuracy seen during a phase as its reference, which is unreliable (AGENDA 7).
  An accuracy matrix at phase ends replaces it in step 6.
- `routing/hit_rate` is misleading when a context mixes phases (AGENDA 19, step 6).

**Metrics cleanup (04dd109):** one namespace for both runners; the `prototype` mode renamed to
`routed`; legacy keys removed. The old and new evaluators were verified to produce identical values
(the only difference is a float32-vs-float64 sum in one legacy loss, ~1e-8).

## Step 3: Making ResNet-18 learn

**Problem:** no ResNet-18 benchmark run on the earlier branch had ever learned. Every phase was at
chance level, and the headline 0.53 was an average of chance-level phases. SimpleCNN did learn.

**Diagnostics E1–E6** (`scripts/learnability.py`; ResNet-18, CIFAR-10 phase 0, chance = 0.5):

| Experiment | Served model | After BN re-estimation | Local |
|---|---|---|---|
| E1 local training only | – | – | 0.96 |
| E2 FedAsync | 0.50 | 0.92 | 0.89 |
| E3a bank, base α 0.1 | 0.50 | 0.71 | |
| E3b bank, base α 0.5 | 0.50 | 0.92 | |
| E3c bank, base α 0.9 | 0.51 | 0.93 | |
| E4a bank, no LoRA | 0.50 | 0.82 | |
| E4b LoRA product mixing | 0.50 | 0.78 | |
| E6 ImageNet-pretrained, bank | 0.93 | 0.95 | 0.98 |

**Decision: re-estimate BatchNorm statistics on arrival** (`client.bn_recalibration=arrival`): each
vehicle, training or test, re-estimates the running statistics on its own unlabelled data before
using the model. Also **ImageNet initialisation** where it exists (`model.init=auto`). (d474553)
- Cause: averaged BN running statistics do not match averaged weights, so the served model sits at
  chance (E2: 0.50 served, then 0.92 after re-estimation). This failure is generic to asynchronous FL
  with BatchNorm and is not specific to our method.
- Rejected: **freezing BN during local training** (c8bab4d style). The vehicles then fail even
  locally: the loss stays at ln 2 on 2-class phases.
- Rejected: **local BN in the style of FedBN / SiloBN** *(verify)*. These keep BN statistics on each
  client across rounds, which stateless vehicles cannot do.
- Not tested: **swapping BN for GroupNorm.** It changes the architecture and discards the ImageNet
  BN statistics. Possible future ablation.
- Paper: name the BN-statistics failure explicitly (served model at chance despite good local
  models). Relate the fix to test-time BN adaptation (e.g. Schneider et al., NeurIPS 2020,
  *(verify)*). The re-estimation uses only unlabelled local data, so it fits the stateless setting.
- Ablation: preset `no_bn_recal` (0.63 vs 0.70 for full in the step 4 smoke run).

**Decision: keep base α = 0.1.** It was too slow when training from scratch (E3a 0.71). With
pretrained weights plus re-estimation it has not been re-checked, and it trades plasticity against
forgetting. Swept in step 10 (AGENDA 4).

## Step 3c: Context detection

**Problem:** signatures taken from each vehicle's *own trained model* cannot be separated: the gap
between within-phase and cross-phase signatures is −0.39 (iid, `scripts/signature_separation.py`).
The cosine threshold (auto 0.35) therefore either merges everything or explodes into hundreds of
contexts, as in the older ResNet runs with 196–782 contexts.

**Bake-off** over all 24 configurations (`scripts/context_detection_bakeoff.py`): signature sources
× decision rules × thresholds.

**Decision: a fixed, frozen ImageNet ResNet-18 context encoder** computes every signature, from
un-augmented data, compressed by an 84-d projection. **Rule:** the two-sample t² statistic on
per-dimension mean and variance, which is about 1 for the same distribution. A new context opens
when t² > k, with **one constant k = 4 for every setup, chosen without test data.** (834f351)
- Evidence:
  - iid: 12/12 configurations give exactly one context per phase, with routing 1.00.
  - niid: zero cross-phase merges, routing 0.90–1.00, but over-splitting (3–8.6 contexts per phase).
  - Gate 3c (all 24 configs, 900 s): iid ResNet 0.75–0.96, SimpleCNN 0.31–0.84.
- Rejected:
  - **Trained-model signatures** (`trained_signature` preset): they never pass. Smoke run 0.24 with
    a catch-all context.
  - **Cosine distance on a fixed reference model:** iid separates perfectly, but the scale is tiny
    (within-phase 0.001, cross-phase ≥ 0.009), so a single threshold cannot serve every setup.
  - **The cos-ratio rule (k = 1):** similar, but weaker.
  - **A coverage-based rule:** infeasible, because no k lies between "split everything" and "merge
    everything".
  - **The auto-threshold regression:** it uses test data (AGENDA 12), so it stays off the default
    path.
- Why t²: it is scale-free (normalised by the pooled variance), so one k transfers across datasets
  and models. It also needs only first and second moments, which are cheap to upload.

**Decision: routing on arrival.** The RSU identifies the context from the arriving vehicle's
signature and sends the shared base plus that context's adapter. A pending context, opened by a
vehicle still in flight, is warm-started from the nearest adapter; its first upload initialises the
adapter by copy.
- Why: vehicles are stateless, so routing must happen on arrival, before training. Warm-starting is
  a design choice that has not been ablated yet (AGENDA 5).

**Accepted for now:**
- niid over-splitting, which step 7b (context consolidation) handles.
- The separate encoder, whose fairness and deployment realism are open (AGENDA 2): SimpleCNN runs
  rely on it entirely, it has a compute cost, and uploading signatures has privacy implications.

## Step 4: Ablation flags and presets

**Decision: every component can be switched off by a flag, and named presets bundle the flags.**
`config/presets/*.yaml` holds 13 presets. A preset may only set method keys (`PRESET_KEYS`), so it
can never change the dataset, model or budget of an experiment. Invalid combinations are rejected,
e.g. `adapters.enabled=false` together with `context.enabled=true`. (9876c44)
- Why: the isolation study (step 10) must change exactly one thing at a time; the guards enforce
  that.

**Preset smoke run** (ResNet-18, CIFAR-10 iid, 150 s, one seed; it only checks that everything runs
and is **not** evidence):

| Preset | Accuracy |
|---|---|
| full | 0.70 |
| no_lora | 0.73 |
| no_compression | ≈ full |
| random_scheduler | ≈ full |
| lora_product | ≈ full |
| no_bn_recal | 0.63 |
| scratch | 0.50 |
| trained_signature | 0.24 |
| fedasync | 0.21 |
| no_context | 0.20 |
| cosine_rule | 0.20 (1 context) |
| sync_fedavg | 0.19 |

- Paper warning: `no_lora` ≥ `full` raises the question of whether LoRA adds anything beyond a
  per-context head and BN (AGENDA 1). This must be settled at full budget across setups and seeds
  before the story commits to LoRA.

## Step 5: The clock (simulated and wall)

**Problem:** time used to be real wall-clock time on one shared GPU. Arrival order, and therefore
staleness and mixing weights, depended on GPU contention: our own concurrent runs, and other users'
processes on the machine. Two runs with the same seed differed. The signature computation cost
nothing. Staleness was measured in real seconds.

**What the literature does:**

| Approach | Used by | Problem |
|---|---|---|
| Real wall clock | Physical testbeds with a few edge devices, one per client (e.g. arXiv 2505.07041, 2305.19831) | Faithful only when each client has its own hardware. On a shared GPU it measures contention between processes, not vehicles. Not reproducible. |
| Virtual clock with *sampled* delays (half-normal, uniform, exponential, fixed per-client mean) | FedBuff (arXiv 2106.06639) and much work building on it (e.g. 2402.09247, 2511.00655) | The durations are invented and ignore what the model actually costs to train and send. |
| Virtual clock driven by *traces* (device compute and network traces × real workload) | FedScale (arXiv 2105.11367), FLINT (arXiv 2302.12862) | Standard for systems claims; needs traces. |
| Discrete-event simulation, timestamped in advance | TU Delft async-FL simulator | Argues that without a global simulated time, simulations have inaccurate global states and cannot be reproduced. |

**Decision: two clocks, with `asynchronous.clock=simulated` as the default.** (c74c9bd)

- **simulated:** a discrete-event virtual clock whose job durations come from *measured* costs:
  - Per-sample training, BN re-estimation and encoder costs are timed on the actual model, batch
    size and data, alone on the GPU, then cached (`.cache/cost_profiles.json`) so every run of a
    setup uses the same numbers.
  - Network time is the real payload bytes divided by bandwidth, plus latency.
  - Each vehicle has a seeded slowdown factor.
  - The job with the earliest simulated finish is always applied first, while Ray still trains all
    jobs in parallel. A run is then a function of its seed.
- **wall:** real time, with arrivals applied in the order Ray finishes them. The same system model's
  network time and vehicle slowdown are slept, so the two clocks differ only in what real hardware
  adds: contention and noise. Kept to measure that difference and as a sanity check.
- Rejected:
  - **Wall clock only:** irreproducible on shared hardware, as above.
  - **Sampled synthetic delays:** they ignore the real cost of the model; the user's objection.
  - **Full device traces:** we have none for vehicles. The OMNeT++ latency material in the repo had
    no throughput traces and was removed as unused legacy code.
- Why this design over the plain literature approaches: it keeps the reproducibility of a virtual
  clock, and every duration still comes from the real model's measured cost and real payload size.
  ResNet is slower than SimpleCNN by the true ratio, and a bigger upload really takes longer.

**Decision: staleness is counted in model versions** (`asynchronous.staleness=versions`): base
staleness is the number of base updates since dispatch, and adapter staleness the number of updates
to *that context's* adapter since dispatch.
- Why: FedBuff and FedAsync define staleness this way, and it does not depend on the clock.
  Per-context adapter staleness is new to our setting: an adapter that other contexts' vehicles do
  not touch does not go stale from their uploads.
- Rejected: seconds, which is what the old code used. They are clock-dependent, and seconds on a
  shared GPU are noise. `staleness=seconds` remains available for comparison.
- Consequence: the effective FedAsync weights change (with 5 vehicles in flight, staleness settles
  at about 4, weight (4+1)^-0.5 = 0.45 vs ~0.27 with seconds), so the mixing rates must be re-checked
  (AGENDA 4, 21; step 10).
- Confirmed by the user 2026-12-26: keep versions; sweep the system-model numbers in step 10.

**Assumptions to state and sweep in the paper** (`system.*`):
- `speed_spread` 0.5: log-normal slowdown, median 1. With 5 vehicles that gave factors 0.65–1.94.
- `compute_scale` 1: vehicles are as fast as the profiling GPU. Real in-vehicle hardware is slower;
  this changes the compute-to-communication ratio.
- Bandwidth 100 Mbit/s down, 50 Mbit/s up, 0.01 s latency per transfer.
- These are assumptions, not measurements. Sweep them, or justify them with a cited vehicular link
  study (AGENDA 20).

**Notes:**
- A vehicle uploads the full model (the base is not frozen). With ResNet-18 that is 46 MB each way,
  which dominates a job: about 11 s of a 13–17 s job at the default bandwidths. The communication
  cost of the method is therefore not small, which matters for the paper (step 6 reports bytes).
- The wall clock can only slow a vehicle down (sleeping); it cannot make a vehicle faster than the
  real hardware.
- The sync runner reports simulated time with the same model: a round lasts as long as its slowest
  participant.

**Results** (ResNet-18, CIFAR-10 iid, budget 300 s, one seed; W&B group `step5_clock`, 2026-12-26):

| Run | Accuracy | Uploads | Staleness, base mean / max | Adapter staleness mean | Real time |
|---|---|---|---|---|---|
| simulated, full (A) | 0.928 | 100 | 3.9 / 7 | 3.5 | 172 s |
| simulated, full (B) | 0.931 | 100 | 3.9 / 7 | 3.5 | 172 s |
| wall, full (A) | 0.923 | 87 | 3.9 / 7 | 3.4 | 304 s |
| wall, full (B) | 0.924 | 87 | 3.9 / 7 | 3.4 | 304 s |
| simulated, fedasync | 0.232 | 110 | 3.9 / 7 | – | 120 s |
| wall, fedasync | 0.246 | 104 | 3.9 / 6 | – | 303 s |
| sync FedAvg (5 rounds) | 0.195 | 25 | – | – | 72 simulated s |

- **The simulated runs repeat exactly at the event level:** the same uploads, order, times,
  contexts and staleness. Final accuracy still differs by 0.002, from non-deterministic GPU
  arithmetic inside training. We do not force bit-exact kernels; neither does published work.
  Run-to-run variance is handled with several seeds (step 9).
- **The clocks agree on everything the method sees:** staleness distributions and context
  structure are the same, and accuracy is within 0.01.
- **The wall clock completes 13 % fewer uploads in the same budget.** Five jobs share one GPU, so
  each real job runs slower than its solo-measured cost. In the simulated clock every vehicle has
  its own hardware, which is the scenario.
- **The simulated clock is also faster in real time** (172 s vs 304 s for 300 s of budget),
  because it does not sleep through network time.
- **Not budget-matched:** the sync FedAvg run took 72 simulated seconds against the async runs'
  300. Matching sync to the time budget is step 8.

## Step 6: Metrics

**Decision: an accuracy matrix filled in at phase ends**, giving the standard continual-learning
metrics: ACC (mean of the last row), BWT (Lopez-Paz & Ranzato, 2017) and average forgetting
(Chaudhry et al., 2018), for the routed and oracle modes. (f2fb95a)
- Rejected: **the running BWT used before** (best accuracy while the phase was current, minus
  accuracy now). Its reference point depended on where evaluations happened to fall, so it changed
  with `eval_every`. The no_lora smoke run reported +0.69 BWT purely because of this.
- Rejected: **forward transfer (FWT).** It needs an independently trained reference model per
  phase; most federated continual-learning papers do not report it. Easy to add later if a
  reviewer asks.
- Detail: in the asynchronous runner a phase "ends" at the clock time of its boundary. Uploads of
  jobs dispatched before the boundary but arriving after it count towards the next row. This is
  inherent to asynchrony, and it is the same for every method.

**Decision: context-quality metrics computed from the context × phase upload table**: purity,
contexts per phase, NMI; plus `routing/strict_hit_rate` (routed to the phase's dominant context).
- Why: `routing/hit_rate` reported 1.0 for a catch-all context (`trained_signature`, AGENDA 19).
  Purity catches mixing, contexts-per-phase catches splitting, and NMI summarises both.
- Phase labels are used only to score these metrics; they never feed a decision.

**Decision: the `auto` threshold was removed** (it fit a regression on test data). `context.threshold`
is a fixed number, 0.35 by default: the value `auto` produced in every earlier run, so no result
changes. The default t² rule never used it (k = 4).

**Results** (ResNet-18, CIFAR-10 iid, one seed; W&B group `step6_metrics`, 2026-12-26):

| Run | ACC | BWT | Forgetting | hit / strict hit | Purity | NMI | Contexts per phase |
|---|---|---|---|---|---|---|---|
| full (simulated, 300 s) | 0.929 | +0.013 | −0.004 | 1.00 / 1.00 | 1.00 | 1.00 | 1.0 |
| trained_signature (300 s) | 0.218 | −0.795 | 0.795 | 1.00 / 0.54 | 0.30 | 0.08 | 3.0 |
| full (wall, 150 s) | 0.880 | +0.04 | ≈ 0 | 1.00 / 1.00 | 1.00 | 1.00 | 1.0 |
| sync FedAvg (10 rounds) | 0.197 | −0.971 | 0.971 | – | – | – | – |

- The new metrics expose the catch-all failure that `hit_rate` hid: 1.0 hit rate, but strict hit
  0.54, purity 0.30, NMI 0.08.
- FedAvg forgets almost everything in class-incremental phases (it learns each phase to ≥ 0.94,
  then drops to 0): the expected baseline behaviour, now measured properly.
- Paper note: the full method shows no forgetting, and even slightly positive BWT. Earlier phases
  keep improving because each context has its own head and BN, and the base moves slowly. State
  clearly that this is with *routing*, not task labels.

**Audit (2026-12-26):** every logged metric was recomputed independently from the raw run files
(accuracy matrix vs phase-end rows, ACC/BWT/forgetting, purity, contexts per phase, NMI, hit and
strict hit per test vehicle, pooled accuracy from per-vehicle results, staleness from the upload
timeline, bytes) on the simulated, wall, trained_signature and sync runs: 149 checks, all match.
Two redundancies were removed: the evaluation at t = budget duplicated the final one (the final
evaluation is now the last row of metrics.csv), and `final/*/avg_seen_acc` duplicated
`final/cl/*/acc`. Intentional aliases are listed in METRICS.md.

**Decision: communication reported as bytes per useful upload** (`comm/mb_per_upload`), alongside
the cumulative byte counters from step 5.

---

## Step 7: Scenarios

**Decision: a phase trains one *true context*, given by `scenario.schedule`.** Default
`[0, 1, ..., P-1]` (identical to before). A recurring stream such as `[0, 1, 2, 0, 1]` revisits
contexts. True contexts are used only for scoring: the accuracy matrix has one column per true
context, context purity / NMI / strict hit are scored against them, and a recurring context is
tested on the same test set each time. The RSU never sees them.
- Why: phase number and context are different things once contexts recur. Scoring against phases
  would call a correctly reused adapter a "mixed" context.
- Matrix metrics on a schedule: ACC over contexts seen so far; BWT and forgetting over contexts
  trained before, excluding the one being trained now; BWT compares with the last phase that
  trained the context, forgetting with the best value since its first training. Both reduce to
  Lopez-Paz & Ranzato / Chaudhry et al. on the default schedule.
- New metric `context/reuse_rate`: share of a returning context's uploads sent to a context that
  already held it. The recurring-context claim ("the RSU remembers a condition it has seen")
  needs a number of its own; purity and NMI would not separate reuse from a fresh, pure context.
- A recurring phase re-partitions the context's data with a new seed, so vehicles bring other
  samples of a condition they saw before (as returning traffic would).

**Decision: domain-incremental contexts are CIFAR-10-C-style corruptions** (Hendrycks & Dietterich,
2019) applied on the fly: clear, night (dark + sensor noise), fog (smooth haze), rain (slanted
streaks), blur (horizontal motion), severity 1-5 (default 3). Each context gets a disjoint shard of
the images (so no image appears under two conditions) and all classes.
- Why: it gives the driving-condition story ("rain", "night") on every dataset and model we have,
  with known severity and no download. The corruption of each image is fixed by
  (seed, domain, index), so test images never change between evaluations.
- Rejected for now: a real driving dataset (BDD100K weather / time of day). More convincing, but
  224 px images and a heavy pipeline; planned as the real-world benchmark once the method is
  settled (AGENDA 23). Severity sweep: step 10.

**Decision: seeded class order** (`scenario.class_order: shuffled`, a permutation drawn from the
seed). Default `natural`, so earlier results stay comparable; paper runs use shuffled across seeds
(step 9), as continual-learning papers do.

**Decision: pools larger than the worker count** (e.g. 20 vehicles, 5 in flight) are a config, not
code: the scheduler already chose from the idle pool. Verified: 20 vehicles each uploaded 3 times
in round-robin order.

**Evidence (W&B group `step7_scenarios`, 150 simulated s, 5 phases, seed 42):**

| Run | Accuracy | Contexts | Purity / NMI | Reuse | BWT |
|---|---|---|---|---|---|
| ResNet-18 recurring domain [0,1,2,0,1] | 0.700 | 3 | 1.0 / 1.0 | 1.0 | +0.050 |
| ResNet-18 domain (5 conditions) | 0.615 | 5 | 1.0 / 1.0 | - | +0.095 |
| ResNet-18 recurring class [0,1,2,0,1] | 0.867 | 3 | 1.0 / 1.0 | 1.0 | +0.027 |
| ResNet-18 recurring class, shuffled | 0.884 | 3 | 1.0 / 1.0 | 1.0 | +0.030 |
| ResNet-18 pool 20 | 0.778 | 5 | 1.0 / 1.0 | - | +0.027 |
| SimpleCNN recurring domain | 0.393 | 3 | 1.0 / 1.0 | 1.0 | +0.011 |
| SimpleCNN recurring class | 0.713 | 3 | 1.0 / 1.0 | 1.0 | -0.001 |
| SimpleCNN pool 20 | 0.690 | 5 | 1.0 / 1.0 | - | -0.019 |
| ResNet-18 recurring domain, no_context | 0.713 | 1 | 0.49 / 0.0 | - | +0.057 |
| ResNet-18 recurring domain, sync FedAvg | 0.438 | - | - | - | -0.664 |
| ResNet-18 recurring domain: CIFAR-100 / GTSRB / MNIST / EuroSAT / SVHN | 0.286 / 0.546 / 0.919 / 0.707 / 0.610 | 3 each | 1.0 / 1.0 | 1.0 | +0.05 to +0.09 |
| SimpleCNN recurring domain GTSRB | 0.418 | 3 | 1.0 / 1.0 | 1.0 | +0.087 |

Every metric of all 16 runs was recomputed from the raw files by the audit (782 checks, all match).

- Context detection is exact on every scenario, dataset and model, including recurring conditions.
- **Open (AGENDA 22):** on recurring conditions, no_context matches the full method (0.713 vs
  0.700). With all classes present in every condition, a pretrained shared model with BN
  re-estimation does not forget at severity 3. Whether adapters pay off under domain shift is a
  step 10 question (severity sweep, longer budgets, seeds). It shapes how the paper argues for
  adapters.
- Sync FedAvg forgets under domain shift (BWT -0.66), mostly from averaged BN statistics: the
  sync runner has no BN re-estimation yet (step 8 parity).

**Component check (2026-12-26, W&B group `component_check`, ResNet-18, 900 simulated s, seed 0;
no_lora and more seeds deferred to step 10):**

| Setting | full | no_context | Gap | Forgetting full / no_context |
|---|---|---|---|---|
| CIFAR-10 class-IL | 0.962 | 0.194 | +0.769 | 0.000 / 0.957 |
| CIFAR-10 domain sev 3 recurring | 0.853 | 0.844 | +0.009 (tie) | -0.004 / 0.018 |
| CIFAR-10 domain sev 5 recurring | 0.766 | 0.715 | +0.051 | -0.002 / 0.067 |
| CIFAR-100 class-IL | 0.820 | 0.180 | +0.640 | 0.001 / 0.789 |
| CIFAR-100 domain sev 5 recurring | 0.490 | 0.438 | +0.052 | -0.002 / 0.083 |

- Per-context adapters win decisively when contexts change the task (class-IL) and by ~5 points
  when the domain shift is strong (severity 5), on both datasets; the shared model forgets,
  ours does not. At severity 3 they tie: brightness/contrast shifts are largely absorbed by BN
  re-estimation on arrival, which no_context also has (AdaBN-like), and domain-IL forgets far
  less than class-IL in general (van de Ven et al., three scenarios of continual learning).
- Paper framing: the adapters' value grows with how much a context changes the task or the
  image statistics beyond what normalisation can undo. Step 10 maps this (severity sweep, BN
  re-estimation pairs, distinct vs recurring, mixed class + domain shift).
- Context detection exact in every run (routed = oracle).

---

## Step 7b: Non-iid over-splitting (context consolidation)

**Cause.** A signature is one feature mean (+ variance). Non-iid vehicles of the same context hold
different class mixes, so their means differ for real; with hundreds of images the t² test detects
it and opens a new context (6-12 contexts per true context).

**Bake-off** (`scripts/niid_bakeoff.py`, offline: signatures from the frozen encoder, the RSU's
online assignment replayed). Settings: 6 datasets x class-/domain-IL (severity 3) x iid / Dirichlet
alpha 1.0, 0.5, 0.1 x 5 / 20 vehicles x distinct / recurring schedule (192). "Good" = at most 1.5
contexts per true context and purity >= 0.99. Label-free candidates on all six datasets; the
label-aware C5r on CIFAR-10, CIFAR-100 and GTSRB (79 settings; the answer was clear).

| Rule | Class-IL niid: contexts per true context | Class-IL purity min | Domain-IL niid: contexts per true context | Breaks iid class-IL? |
|---|---|---|---|---|
| C0 today (t² > 4) | 6.7-10.6 | 0.94 | 4.2-11.3 | no |
| C1 effect-size gate (δ 0.1) | 1.5-2.8 | 0.20 | 1.0-2.9 | yes (8/24 pure) |
| C2 hull of member signatures | = C0 (start-up: one member per context) | | | no |
| C3 coverage (k-means parts) | 1.3-11 | 0.20 | 1.1-12 | yes |
| C4 merge later (δ 0.1) | 1.3-2.4 | 0.20 | 1.0-2.7 | yes |
| C5r label-aware + merge | **1.00 / 1.05 / 4.4** (α 1 / 0.5 / 0.1) | **0.99** | **1.00 / 1.00 / 1.12** | no |

- **Separability diagnostic:** effect size between vehicle signatures, same true context vs
  different. Class-IL non-iid: the largest within-context distance exceeds the smallest
  cross-context one in 23/24 (α 1), 24/24 (α 0.5) and 24/24 (α 0.1) settings (medians 0.18-2.2 vs
  0.03-0.04). With 2 classes per context, a 90% cat vehicle and a 90% dog vehicle differ as much as
  two class groups do: which classes belong together is defined by time, not by appearance, so
  **no label-free rule on these signatures can fix class-IL non-iid**. Any rule that merges more
  starts merging true contexts and breaks iid class-IL.
- **C5r (label-aware):** the vehicle also sends per-class means/variances. The RSU compares the
  vehicle with the context's class means mixed in the vehicle's own proportions (the mix cancels;
  a new condition shifts every class; new classes share nothing), merges contexts that share
  classes and match (keeps the larger adapter), and routes unlabeled test vehicles by the best
  mixture of each context's class means. Same k = 4, no new tuned constant. Never merged true
  contexts (purity >= 0.99 everywhere); routing >= 0.98 everywhere; recurring contexts reused.
  Remaining weakness: extreme non-iid class-IL (α 0.1, mostly 20 vehicles), where vehicles hold one
  class each and share none, still splits (safely: pure, routing 1.0).
- A first version (C5: per-class tests averaged) lost power with few images per class (CIFAR-100,
  20 vehicles: merged two conditions) and routed test vehicles by the pooled mean (failed under
  skew); C5r fixes both.

**Decision: today's label-free rule stays the default; the label-aware mode is an option**
(`context.label_aware.enabled`, preset `label_aware`, off in `full`).
- Why not the default: it uploads which classes a vehicle holds and their per-class feature
  statistics, a disclosure beyond plain federated learning (precedent: class prototypes in
  FedProto, Tan et al. 2022; model updates leak labels anyway, e.g. iDLG, but that is not a
  defence a reviewer accepts). The paper's main claim stays label-free context identification.
- Why build it: it removes over-splitting where the label-free rule cannot, and lets step 10
  measure what over-splitting actually costs. If the cost is small, the default suffices; if large,
  the option has a measured, stated privacy trade-off.
- Rejected: merging by time (contexts active in the same window): it would exploit the simulation's
  sequential phases.
- What a context is (AGENDA 26): one phase = one context is right for the simulation (a vehicle's
  class mix is random and vehicles never return, so per-mix adapters would be per-vehicle
  personalisation with nobody to serve); a persistent mix in reality can be a context of its own.

**Also fixed in step 7b:** vehicles with no data in a phase (non-iid, small α, many vehicles)
crashed the data loader; they now get no loader and contribute nothing (async and sync). Corruptions
are seeded by the original image index (two vehicles no longer share a noise pattern).

**Step 7b verification** (seed 42, 300 simulated s, eval every 60 s, Dirichlet non-iid; W&B group
`step7b_label_aware`).
- Tests: 12 new (`tests/test_label_aware.py`); full suite 515 passed.
- Default unchanged: an exact repeat of step 7's ResNet-18 recurring class-IL run gives the same
  upload log (43/43 rows identical except wall time) and routing table (50/50); accuracy 0.8671 vs
  0.867 (GPU nondeterminism).
- Bake-off replay with the real `ContextBank` vs the reference rule: identical in 65/73 settings. The
  rest are vehicles with no class of >= 5 images: the framework falls back to the pooled
  label-free t² and joins the nearest context; the reference opened a context that never merged.
  The framework's choice gives 3-6 contexts (purity 0.98-0.99) where the reference gave 6-29 (1.0).
- Metric audit (every logged metric recomputed from the raw run files): 659 checks, 0 failures on
  all 13 runs. bytes_up = jobs x (model + signature) + whole per-class records (0.8-28 per job).
- Default (`full`) vs `label_aware`, recurring schedule [0,1,2,0,1] unless noted:

| Setting | Contexts (default / LA) | Strict hit | Routed acc | Oracle acc | Reuse |
|---|---|---|---|---|---|
| ResNet-18 CIFAR-10 class-IL, α 0.5 | 20 / 3 | 0.30 / 1.00 | 0.530 / **0.824** | 0.839 / 0.824 | 0.28 / 1.00 |
| ResNet-18 CIFAR-10 domain-IL sev 3, α 0.5 | 25 / 3 | 0.04 / 1.00 | 0.579 / **0.738** | 0.699 / 0.738 | 0.00 / 1.00 |
| ResNet-18 CIFAR-10 class-IL, 20 veh., α 0.1, distinct phases | 14 / 5 (3 merges) | 0.00 / 1.00 | 0.452 / **0.509** | 0.519 / 0.509 | n/a |
| ResNet-18 CIFAR-100 class-IL, α 0.5 | 25 / 3 | 0.08 / 1.00 | 0.434 / **0.569** | 0.524 / 0.569 | 0.00 / 1.00 |
| SimpleCNN CIFAR-10 class-IL, α 0.5 | 20 / 3 | 0.40 / 1.00 | 0.530 / **0.618** | 0.643 / 0.618 | 0.41 / 1.00 |
| SimpleCNN CIFAR-10 domain-IL sev 3, α 0.5 | 25 / 3 | 0.08 / 1.00 | 0.276 / **0.402** | 0.332 / 0.402 | 0.00 / 1.00 |

  Purity 1.0 in every run except default 20-vehicle α 0.1 (0.97). Forgetting at 20 vehicles α 0.1:
  0.128 default vs 0.000 label-aware.
- Reading: over-splitting costs 0.06-0.29 routed accuracy, mostly through routing (strict hit
  0-0.4) and lost reuse of recurring contexts. The label-aware mode recovers exactly one context per
  true context, routes perfectly, and routed = oracle. Under class-IL the default's *oracle* is
  0.01-0.03 higher: its oracle ensembles many split adapters, a test-time luxury the routed model
  cannot use. Under domain-IL and CIFAR-100, pooling the split data into one adapter wins outright.
- The paper's framing is unchanged: label-free is the default and the main claim; these numbers
  measure what it costs under non-iid and what the stated privacy trade-off buys back. Multi-seed
  and the persistent-skew scenario come in step 10.
- Seen while auditing: a vehicle with no data in its phase still counts as a job (`train/uploads`,
  a full model download and upload in `comm/*`, a `context = -1` row in the upload log) but
  updates nothing and bumps no version. 27 of 122 jobs at 20 vehicles α 0.1; none elsewhere. AGENDA 27.
- **Fixed (8e8c05b):** such a vehicle now sends a 4-byte "no data" report only (no model download,
  training or upload) and is counted in `train/empty_jobs`, not `train/uploads`. At 20 vehicles
  α 0.1 the freed time goes to vehicles with data: 120 real uploads (was 95) + 46 empty jobs.
  Runs without empty vehicles are unchanged (step 7 repeat: 43/43 upload rows identical).
- **Fallback kept (decided 2026-12-31):** in the label-aware mode, a vehicle with no class of >= 5
  images joins the nearest context by the pooled label-free statistic.

---

## Step 8: synchronous mode of the full method

**Problem.** `mode=sync` was Flower FedAvg on the whole model: contexts logged but unused, central
evaluation without test-time BN re-estimation, length in rounds. Comparing it with async compared
two methods and two evaluations at once.

**Decision: one runner, two schedules** (`runners/simulation.py`; Flower's loop retired to
`legacy/runners/flower_sync_runner.py`). Sync rounds use the same Ray workers, signatures, routing
on arrival, local training, system model, evaluator and metrics as async. A round:
1. selects `synchronous.vehicles_per_round` vehicles (default `asynchronous.max_workers`: the RSU
   serves as many vehicles at once in both modes);
2. routes each on arrival and sends all of them the same model version;
3. lasts as long as its slowest job on the simulated clock (a round that cannot finish within the
   budget is not started);
4. averages its uploads (`RSUServer.aggregate_round`): the shared base = sample-weighted mean of all
   participants (FedAvg); each context's adapter = weighted mean of the participants routed to it
   (a new context starts from that mean); contexts without participants keep theirs. Staleness is 0.
- **Why our own loop, not Flower's:** identical training, routing and evaluation is the point of
  the comparison; Flower stays as the message types, as in async.
- **Why simulated seconds, not rounds:** both modes are compared at equal simulated time (the
  paper's x-axis); `synchronous.num_rounds` is rejected with a pointer.
- **Why no mixing rate in sync:** that is FedAvg as published; a server learning rate is a step 10
  question.
- **Why the same capacity:** with all 20 vehicles per round (Flower's default), the first 20-vehicle
  run moved 2.2x the uploads and bytes of async; with `vehicles_per_round = max_workers` the
  modes differ only in schedule and aggregation.
- Presets: `sync` (the full method in rounds; combines: `sync,label_aware`, `sync,no_context`),
  `sync_fedavg` (one model, no contexts, no adapters). Sync needs the simulated clock.
- Also fixed: LoRA product mixing crashed on layers narrower than r (e.g. a head with fewer classes
  than r, as in the step 10 rank sweep); the existing components are kept and padded with zeros
  (identical output where it worked before).

**Verification.**
- Tests: 551 pass, including 8 new (`tests/test_sync.py`: per-context round means, unweighted
  rounds, empty vehicles, plain FedAvg without adapters, LoRA product means, config and presets).
- Async unchanged (same seed, before vs after step 8, three settings): upload logs 43/43, 120/120,
  120/120 rows identical; routing tables 50/50; assignments identical; accuracy within GPU
  nondeterminism (|Δ| <= 0.0044 pooled; two runs of identical logic differed by 0.0015).
- Metric audit with sync checks (staleness 0; each round ends exactly at its longest job; no vehicle
  twice in a round; nothing past the budget): 0 failures on all step 8 runs.

**Results** (seed 42, iid, 5 vehicles, recurring schedule [0,1,2,0,1], 300 simulated s; W&B group
`step8_sync`):

| Setting | async `full` | sync `full` | sync FedAvg |
|---|---|---|---|
| ResNet-18 CIFAR-10 class-IL | 0.909 (88 uploads) | **0.959** (70) | 0.277 (85; forgetting 0.98) |
| ResNet-18 CIFAR-10 domain-IL sev 5 | 0.675 (87) | **0.781** (70) | 0.743 (85) |
| SimpleCNN CIFAR-10 class-IL | **0.747** (842) | 0.688 (440) | 0.198 (255) |
| ResNet-18 class-IL, α 0.5, label-aware | 0.824 (step 7b, 91) | **0.951** (65) | |
| ResNet-18 class-IL, 20 vehicles, α 0.1, distinct phases | **0.501** (120 + 46 empty) | 0.438 (80 + 20 empty) | |

- Contexts and routing are perfect in every 5-vehicle sync run (3 contexts, purity 1.0, strict
  hit 1.0): routing on arrival works identically in rounds. At 20 vehicles α 0.1 sync over-splits
  like async (14 contexts, purity 0.93).
- The per-context adapters are what prevents forgetting in both modes: sync FedAvg forgets class-IL
  almost completely (0.28 vs 0.96).
- **Sync beats async on ResNet-18 by 5-11 points.** With 5 vehicles and speed spread 0.5, sync waits
  little for stragglers (70 vs 88 uploads), and a round replaces the base with the mean of 5 uploads,
  while async mixes each upload into the base at 0.1 x (s+1)^-0.5 x n/N: the base barely moves in
  300 s. With many short jobs (SimpleCNN: 842 uploads) or many heterogeneous vehicles (20 vehicles,
  α 0.1: 120 vs 80 uploads) async wins. This measures the async mixing
  rates as much as asynchrony (AGENDA 4, 21) and must be resolved before the paper's async claim:
  AGENDA 28.

---

## Literature weaknesses we address (running list for the related-work and experiments sections)

1. **Asynchrony measured on shared hardware.** Wall-clock async results on one GPU depend on
   contention and are not reproducible; synthetic delay distributions ignore model cost. We use a
   measured-cost virtual clock (step 5).
2. **Task-aware evaluation.** Continual-learning results that know the task identity at test time
   overstate deployability. Our headline is routed and task-free, with oracle as an upper bound.
3. **BatchNorm in asynchronous FL.** Averaging running statistics breaks served models; methods that
   keep BN local need client state. We re-estimate on arrival without state.
4. **Threshold tuning on test data.** Context or cluster thresholds are often tuned on test data.
   We use one constant k for every setup, chosen without test data; the legacy test-data formula
   was removed (step 6).
5. **Continual-learning metrics taken at arbitrary times.** BWT measured at evaluation intervals
   depends on the interval; we fill the accuracy matrix at phase ends (step 6).

## Must state in the paper (assumptions and limitations)

- Contexts are simulated: class groups (class-incremental) or synthetic CIFAR-10-C-style driving
  conditions (domain-incremental), not real driving data (AGENDA 23).
- The fixed public context encoder: its cost (charged in the simulated clock from step 5 on) and
  the privacy of uploading feature means and variances (AGENDA 2).
- The system-model parameters of step 5.
- Single seed so far (step 9 adds seeds).
- Precomputed signatures: identical to computing them on arrival because the encoder is fixed, and
  their cost is charged from step 5.
