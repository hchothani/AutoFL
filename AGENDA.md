# AutoFL: running agenda

The steps still to complete, and the open questions and known weaknesses to address along the way.
Kept up to date as we work. Decisions already taken, with their evidence, are in DECISIONS.md.
Each open item says which step resolves it. When a step or item is finished, move it to
"Resolved" with the outcome.

## Roadmap: steps yet to complete
Steps 1-7 (housekeeping, fair evaluation, context detection, ablation flags + presets, clock,
metrics, scenarios) and the metrics cleanup are done. Each step is outlined and approved before it is built.

- **Step 7b: Context consolidation.** Merge contexts that belong together (niid over-splitting);
  absorbs the earlier merge step. *Closes 3.*
- **Step 8: Sync runner.** Full method in the sync runner and evaluation parity (test-time BN
  re-estimation). *Closes 9 (sync part), 17.*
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
   and whether baselines may use it too. *Discussion now.*
3. **niid over-splitting.** No cross-phase merges, but 15-43 contexts (one per vehicle per phase for
   CIFAR-100, 5 vehicles); routed accuracy trails oracle by up to 0.16. *Step 7b (context
   consolidation).*
4. **Base mixing rate.** 0.1 was too slow from scratch (E3); not re-checked with pretrained
   weights + BN re-estimation, where it trades plasticity against forgetting. *Step 10 sweep.*
5. **Warm start of a pending context** (served the nearest existing adapter until its first
   upload): a design choice that has not been ablated. *Step 10.*

### Evaluation and fairness
7. *(resolved in step 6, see Resolved)*
8. **Headline metric**: routed (signature routing, deployment-faithful) is primary; oracle needs phase
   labels and is only an upper bound. Confirm for the paper.
9. **Test-time BN re-estimation** on each 200-sample test chunk is applied to our method; baselines
   must get exactly the same treatment. The sync runner's central evaluation does not do it yet.
   *Step 8 (sync), step 11 (baselines).*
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
17. **Sync runner** is plain FedAvg with legacy logged-only contexts. *Step 8.*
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
- Metrics cleanup: one namespace for both runners, `prototype` mode renamed `routed`, run files
  documented in METRICS.md (04dd109). Values identical to before; verified end to end on GPU
  (W&B group `metrics_check2`, 2026-12-26).
