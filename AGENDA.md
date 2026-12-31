# AutoFL: running agenda

The steps still to complete, and the open questions and known weaknesses to address along the way.
Kept up to date as we work. Decisions already taken, with their evidence, are in DECISIONS.md.
Each open item says which step resolves it. When a step or item is finished, move it to
"Resolved" with the outcome.

## Roadmap: steps yet to complete
Steps 1-8 (housekeeping, fair evaluation, context detection, ablation flags + presets, clock,
metrics, scenarios, the optional label-aware mode (7b), sync mode of the full method) and the
metrics cleanup are done. Each step is outlined and approved before it is built.

- **Step 8b: Speed.** Make runs fast enough for the step 9/10 matrices (hundreds of runs), with
  identical results: profile first, then the items in 25, each checked against the current code
  on the same seed. *Closes 25.*
- **Step 9: Multi-seed matrix runner.** Seeds x setups x presets in one command, with aggregation.
  *Closes 13.*
- **Step 10: Isolation study.** Every component ablated across iid/niid x datasets x models: LoRA vs
  head + BN, base and adapter mixing rates re-tuned under version staleness (the effective
  FedAsync weight rose from ~0.27 to ~0.45 in step 5), warm start, the rest of the presets, and a
  sweep of the system-model numbers (speed spread, compute_scale, bandwidth), and the
  domain-incremental severity sweep with the full method against no_context. *Closes 1, 4, 5,
  20, 21, 22.*
- **Step 11: SOTA baselines.** Asynchronous and continual FL baselines under the same evaluation
  (including test-time BN re-estimation), tuned constants. *Closes 9 (baselines), 16.*
- **Step 12: Publish-ready repository.** See item 18.

### Step 10 plan: everything to sweep (running list; size it after step 8b)

A full factorial is impossible, so: a **core grid** of settings, every component and parameter
varied **one at a time** around the defaults on that grid, **pairs** where an interaction is
suspected, **3+ seeds** for everything, and per-seed paired differences against `full` (decision
rule of the component check: >= 2 points, same sign on every seed).

**Core grid (settings every ablation is run on):** ResNet-18 x {CIFAR-10, CIFAR-100, GTSRB} x
{class-IL, domain-IL severity 5 recurring} x {iid, niid alpha 0.5}, shuffled class order, 900 s.

**A. Settings (how general is the result)**
- Datasets: all six (cifar10, cifar100, gtsrb, mnist, eurosat, svhn).
- Models: resnet18 (pretrained), simple_cnn (scratch), one edge model (mobilenet_v3_small).
- Data split: iid; niid alpha {0.1, 0.5, 1.0} (after step 7b).
- Scenario: class-IL; domain-IL; **mixed class + domain shift** (new classes *and* a new
  condition per context: closest to real driving; needs a small scenario extension).
- Schedule: distinct contexts; recurring [0,1,2,0,1]; long recurring (10 phases, each context
  3+ times); num_phases {5, 10}.
- Domain-IL: severity 1-5 (the tie at 3 vs win at 5 suggests a crossover); each condition alone;
  5 distinct conditions vs recurring (replay effect).
- Pool: num_vehicles {5, 20, 50} x max_workers {5, 10}.

**B. Components (does each part earn its place)**
- no_context (one shared adapter), no_lora (adapter = head + BN), no adapters at all (one model),
  no_bn_recal, no staleness discount, no sample weighting, no compression, no prototype norm,
  trained signature, cosine rule, scratch init, warm start of pending contexts off.
- Pairs: no_context + no_bn_recal and full + no_bn_recal (is BN re-estimation doing the
  adapters' job under domain shift? AGENDA 22); no_lora x dataset size / class count.
- Schedulers: round_robin, random, data_weighted, loss_weighted (pool 20+ only).
- Aggregation: fedasync, asyncfeded, unweighted.

**C. Method hyperparameters (sensitivity; report the curve, not just the best)**
- base.mixing_alpha {0, 0.05, 0.1, 0.2, 0.4} (0 = frozen base) and adapters.mixing_alpha
  {0.5, 0.7, 0.9, 1.0}, under version staleness (AGENDA 4, 21).
- aggregation.staleness.a {0, 0.25, 0.5, 1.0}.
- LoRA: r {2, 4, 8, 16, 32}, alpha/r ratio, placement (all layers vs late layers only).
- Context: k {2, 3, 4, 6, 8} (over-/under-splitting trade-off), prototype ema {0.5, 0.9, 0.99},
  compression target_dim {32, 84, 256, off}.
- Local training: local_epochs {1, 3, 5}, lr {0.003, 0.01, 0.03}, batch_size {16, 32, 64},
  bn_recalibration_batches.
- Evaluation: test-vehicle size {50, 100, 200, 500} (how much unlabeled data routing and BN
  re-estimation need: a deployment question).

**D. System and asynchrony (AGENDA 20)**
- speed_spread {0, 0.5, 1.0}, compute_scale {0.5, 1, 2, 4}, bandwidth up/down {10/5, 50/25,
  100/50} Mbps, latency {0.01, 0.1} s.
- Budget {450, 900, 1800, 3600} s (does the gap grow with training? long runs of the component
  check are the first point).
- Staleness unit versions vs seconds; simulated vs wall clock (one setting, sanity).

**E. Reported for every run:** ACC, BWT, forgetting (routed and oracle), routed-oracle gap,
purity / NMI / contexts per phase, reuse rate, hit / strict hit, uploads, staleness, MB per
upload, total MB, wall time; learning curves for the main figures.

**F. Questions step 10 must answer:** 1 (LoRA vs head + BN), 4 + 21 (mixing rates under version
staleness), 5 (warm start), 20 (system numbers), 22 (adapters under domain shift: severity
crossover, BN re-estimation, replay), plus: when does context separation pay off (shift type and
strength), how sensitive is the method to k, and what does it cost (communication, compute).

Still to decide outside a step: 2 (encoder fairness), 8 (headline metric), 15 (SimpleCNN).

## Open questions

### Method (affects the paper's story)
1. **Does LoRA add value beyond a per-context head + BN?** Preset smoke (ResNet-18 CIFAR-10 iid,
   150 s): `no_lora` 0.733 vs `full` 0.703. Settle at full budget over all setups and seeds.
   LoRA is part of the claimed framework, so the answer shapes the story. *Discussion now; evidence
   in step 10.*
2. **Is the separate frozen ImageNet context encoder a fair assumption?** Every vehicle runs a fixed
   public ResNet-18 to describe its data (SimpleCNN runs rely on it entirely). Questions: deployment
   realism, its compute/communication cost, privacy of uploading per-dimension feature mean/variance,
   and whether baselines may use it too. The optional label-aware mode (step 7b) goes further: it
   uploads per-class statistics, revealing which classes a vehicle holds (like FedProto's class
   prototypes); off by default, and the paper must state the disclosure if it is used. *Discussion now.*
3. **niid over-splitting.** No cross-phase merges, but 15-43 contexts (one per vehicle per phase for
   CIFAR-100, 5 vehicles); routed accuracy trails oracle by up to 0.16. Step 7b bake-off: no
   label-free rule fixes it for class-IL (vehicles of one context differ more than different
   contexts); the optional label-aware mode does (built, off by default). Step 7b GPU pairs (one
   seed, 6 settings): over-splitting costs 0.06-0.29 routed accuracy; label-aware gives one context
   per true context, strict hit 1.0, routed = oracle (DECISIONS, step 7b verification). Remaining:
   multi-seed cost of over-splitting, the persistent-skew scenario (item 26), and the
   no-reportable-class fallback (join nearest, the current choice, vs open new). *Step 10.*
4. **Base mixing rate.** 0.1 was too slow from scratch (E3); not re-checked with pretrained
   weights + BN re-estimation, where it trades plasticity against forgetting. *Step 10 sweep.*
5. **Warm start of a pending context** (served the nearest existing adapter until its first
   upload): a design choice that has not been ablated. *Step 10.*

### Evaluation and fairness
7. *(resolved in step 6, see Resolved)*
8. **Headline metric**: routed (signature routing, deployment-faithful) is primary; oracle needs phase
   labels and is only an upper bound. Confirm for the paper.
9. **Test-time BN re-estimation** on each 200-sample test chunk is applied to our method; baselines
   must get exactly the same treatment. Sync: done in step 8 (shared evaluator). *Step 11
   (baselines).*
10. *(resolved in step 5, see Resolved)*
11. *(resolved in step 5, see Resolved)*
12. *(resolved in step 6, see Resolved)*
13. **Single seed so far.** *Step 9 (multi-seed matrix runner).*
19. *(resolved in step 6, see Resolved)*

### Experimental setup
15. **SimpleCNN is weak on CIFAR-100** (0.17-0.36): a capacity limit. Decide whether to keep it as
    a "small model" axis or drop it.
16. **Preset constants that are choices**: `fedasync` base.mixing_alpha 0.6 (believed to be the
    FedAsync paper's setting, unverified; tune in step 11); `cosine_rule` threshold 0.35 (the old
    auto value).
20. **System-model parameters are assumptions** (step 5): vehicle speed spread 0.5, compute_scale 1
    (vehicles as fast as the profiling GPU), bandwidth 100/50 Mbit/s, latency 0.01 s. With them a
    ResNet-18 job is ~11 s of communication (46 MB each way) and 2-6 s of compute. Justify from a
    cited vehicular-link / in-vehicle-hardware source or sweep them. Decided 2026-12-26: sweep
    them in step 10. *Step 10.*
21. **The mixing rates must be re-checked with version staleness** (kept as the default, decided
    2026-12-26): staleness now settles at about (vehicles in flight - 1) = 4, so each upload's
    FedAsync weight is (4+1)^-0.5 = 0.45 instead of ~0.27 with seconds; base alpha 0.1 and adapter
    alpha 0.9 were set under the old weights. *With 4, step 10.*

22. **Do per-context adapters pay off when contexts are driving conditions?** Step 7 smoke (ResNet-18
    CIFAR-10, recurring clear/night/fog at severity 3, 150 simulated s, one seed): full 0.700,
    no_context 0.713. Pretrained ResNet + BN re-estimation on arrival barely forgets across
    corruptions of the same classes (BWT +0.06 for both), so one shared model does as well. Context
    detection itself is perfect (3 contexts, reuse 1.0). Needs: longer budgets, several seeds, the
    severity sweep (harder conditions), and class-incremental + domain shift combined. This decides
    how the paper frames the adapters (accuracy vs. isolation / safety). *Step 10.*
    Suspects to separate in step 10: (a) BN re-estimation on arrival gives no_context a
    per-condition normalisation anyway (AdaBN-style); test no_context + no_bn_recal and
    full + no_bn_recal; (b) recurrence acts as replay for a shared model; test 5 distinct
    conditions; (c) CIFAR-10 is easy (10 coarse classes, ImageNet-pretrained); CIFAR-100 / GTSRB.
23. **A real driving dataset** (BDD100K weather and time of day, or similar) as the real-world
    benchmark, after the method is settled. The corruptions are CIFAR-10-C style stand-ins.
    *Step 11 or later.*
24. **MNIST "night" is a weak shift** (dark digits on a black background change little:
    mean |dx| 0.09 vs 0.28 on CIFAR-10). Still detected as its own context. Consider per-dataset
    domain lists if MNIST stays in the paper.

25. **Runs are too slow for the step 9/10 matrices.** Component check (2026-12-26): a ResNet-18
    CIFAR-10 run of 900 simulated s takes ~12 min (class-IL) and ~20 min (domain-IL) alone on one
    RTX 4500; two side by side are slower in total (one already saturates the GPU and CPU). To
    profile first (where does a run spend its time), then, in likely order of gain:
    - **Simulated clock without Ray.** With the simulated clock the order of events comes from the
      system model, not from real parallelism, so in-flight jobs can be trained one after another
      in the main process, each when the clock needs its result. Removes 5 worker processes (each
      with its own CUDA context and model copy), the ~46 MB parameter transfer each way per job,
      and Ray startup. Keep Ray for the wall clock. Needs an equivalence test (same events, same
      metrics).
    - **Data on the GPU.** The 32 px datasets fit in GPU memory: keep normalised tensors there and
      do crop/flip augmentation per batch on the GPU, instead of PIL transforms per image in a
      single-threaded DataLoader (num_workers is 0 everywhere).
    - **Corruptions batched on the GPU** (domain-IL is ~1.7x slower than class-IL today: every
      image is corrupted on the CPU with its own conv). Test sets are fixed, so corrupt them once
      and cache; corrupt training batches on the GPU with per-image seeded noise.
    - **Cheaper evaluation** (15-35 s per evaluation): routed and oracle both re-estimate BN for
      every test vehicle; when a vehicle is routed to the oracle's context the oracle result can
      be reused. Batch test vehicles that share a context.
    - **Mixed precision (bf16) and channels_last** for training and evaluation; cudnn.benchmark.
      Check accuracy is unchanged.
    - **Signatures and prototypes as arrays**, not JSON strings, between vehicle and server.
    - **Several GPUs / machines**: the matrix runner (step 9) should spread runs over free GPUs
      one per GPU, not stack them on one.

26. **What is a context?** (state in the paper) A distribution of conditions and classes shared
    by the vehicles of an area or period, not one vehicle's sample: differences future vehicles
    will share should split, differences from which vehicle happened to arrive should not. In the
    simulation a vehicle's class mix is random (Dirichlet), so one phase = one context. In reality
    a persistent mix (highway: mostly cars; school: mostly pedestrians) can be a context of its
    own. *Step 10: a persistent-skew scenario (sub-contexts with fixed class mixes, test vehicles
    that follow them) where the method should split; the label-aware mode, which ignores the mix
    by design, would merge them: measure the trade-off.*
27. *(resolved, 8e8c05b, see Resolved)* **Jobs with no data were counted as uploads.** A vehicle with no images in its phase (extreme
    non-iid, e.g. 27 of 122 jobs at 20 vehicles α 0.1) still adds to `train/uploads`, is charged a
    full model download and upload in `comm/*`, and logs a `context = -1` row, though it updates
    nothing. Proposal: such a vehicle sends only an "empty" signature (no model download or
    upload); count it as `train/empty_jobs`, not as an upload. *Before step 10 (changes metrics).*
28. **Sync beats async on ResNet-18** (step 8, one seed, 5 vehicles, 300 s): class-IL 0.959 vs
    0.909, domain-IL sev 5 0.781 vs 0.675; async wins with SimpleCNN (0.747 vs 0.688) and at 20
    vehicles α 0.1 (0.501 vs 0.438). Likely the async mixing rates (base 0.1 x staleness discount:
    the base barely moves when uploads are few and large) rather than asynchrony itself, and a
    setting with little straggling (speed spread 0.5, 5 vehicles: 70 vs 88 uploads). The paper's
    async claim needs: async with re-tuned mixing rates vs sync at equal time, across speed spread
    and pool size. *Decide: diagnostic before step 8b, or in step 10 (4, 21).*
29. **The oracle ensemble is not an upper bound under impure contexts.** It averages every context
    a phase's uploads went to with equal weight: at 20 vehicles α 0.1 (label-aware) one stray
    phase-2 upload in context 1 sank phase 2's oracle to 0.016 while routing scored ~0.5 (oracle
    0.38 vs routed 0.56). Options: weight by upload count, or the dominant context only. *Decide
    before step 10.*

## Planned housekeeping
18. **Publish-ready repository** (*step 12*, after the experiments so nothing still in use is
    removed): delete what we no longer need (`legacy/`, diagnostic scripts and suites, old run
    outputs and logs, dead configs), remove outdated documentation, and write real documentation
    (README with setup and quick start, architecture of the method, configuration and preset
    reference, metrics (METRICS.md), how to reproduce every table and figure).

## Resolved
- 6, 14 (step 7): scenario.type (class_il | domain_il with CIFAR-10-C-style driving conditions:
  clear, night, fog, rain, blur), scenario.schedule (recurring contexts), seeded class order,
  pools larger than max_workers. Context detection perfect on every scenario, dataset and model
  tested (16 GPU runs, W&B group step7_scenarios); 782 independent metric checks pass.
- 7, 12, 19 (step 6, f2fb95a): accuracy matrix at phase ends (ACC, BWT, forgetting) replaces the
  running BWT; the auto threshold (fit on test data) is removed, default 0.35; context purity,
  contexts per phase, NMI and routing/strict_hit_rate expose catch-all and split contexts.
- 10, 11 (step 5, c74c9bd): simulated discrete-event clock (default) with measured per-sample costs,
  seeded vehicle slowdown and payload-based network time; wall clock kept as a mode; staleness in
  model versions; the signature's compute and upload are charged to each job.
- ResNet did not learn: averaged BN statistics + slow base. Fixed by BN re-estimation on arrival +
  ImageNet initialisation (d474553).
- Context detection from trained-model signatures fails: replaced by a fixed encoder + t^2 rule,
  k = 4 for every setup (834f351); iid exact on all 12 setups.
- Placement of niid merging: step 7b (agreed 2026-12-23).
- 17 (step 8): sync mode runs the full method on the shared runner (FedAvg rounds, per-context
  adapters, same routing, evaluation, clock and capacity as async); async verified unchanged.
- 27 (8e8c05b): jobs of vehicles with no data are `train/empty_jobs`, not uploads, and move no model.
- Metrics cleanup: one namespace for both runners, `prototype` mode renamed `routed`, run files
  documented in METRICS.md (04dd109). Values identical to before; verified end to end on GPU
  (W&B group `metrics_check2`, 2026-12-26).
