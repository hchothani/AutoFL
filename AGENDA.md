# AutoFL: running agenda

The steps still to complete, and the open questions and known weaknesses to address along the way.
Kept up to date as we work. Decisions already taken, with their evidence, are in DECISIONS.md. Each open item says which step resolves it. When a step or item is
finished, move it to "Done" / "Resolved" with the outcome.

## Roadmap: steps yet to complete
Steps 1-5 (housekeeping, fair evaluation, context detection, ablation flags + presets, clock) and
the metrics cleanup are done. Each step is outlined and approved before it is built.

- **Step 6: Metrics.** Accuracy matrix at phase ends (replaces provisional BWT), forgetting,
  communication-cost reporting (bytes are logged since step 5), context-quality metrics (purity,
  strict routing hit), threshold calibration without test data. *Closes 7, 12, 19.*
- **Step 7: Scenarios.** Domain-incremental and recurring contexts, seeded class order, vehicle
  pools larger than the worker count. *Closes 6, 14.*
- **Step 7b: Context consolidation.** Merge contexts that belong together (niid over-splitting);
  absorbs the earlier merge step. *Closes 3.*
- **Step 8: Sync runner.** Full method in the sync runner and evaluation parity (test-time BN
  re-estimation). *Closes 9 (sync part), 17.*
- **Step 9: Multi-seed matrix runner.** Seeds x setups x presets in one command, with aggregation.
  *Closes 13.*
- **Step 10: Isolation study.** Every component ablated across iid/niid x datasets x models: LoRA vs
  head + BN, base and adapter mixing rates re-tuned under version staleness (the effective
  FedAsync weight rose from ~0.27 to ~0.45 in step 5), warm start, the rest of the presets, and a
  sweep of the system-model numbers (speed spread, compute_scale, bandwidth). *Closes 1, 4, 5,
  20, 21.*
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
6. **Class-incremental phases as a stand-in for "contexts"** (rain, construction, ...). The story
   needs domain-incremental and recurring contexts. *Step 7.*

### Evaluation and fairness
7. **BWT is unreliable** when eval_interval is about one phase long (reference = best accuracy
   while the phase was current). Replace with an accuracy matrix at phase ends. *Step 6.*
8. **Headline metric**: routed (signature routing, deployment-faithful) is primary; oracle needs phase
   labels and is only an upper bound. Confirm for the paper.
9. **Test-time BN re-estimation** on each 200-sample test chunk is applied to our method; baselines
   must get exactly the same treatment. The sync runner's central evaluation does not do it yet.
   *Step 8 (sync), step 11 (baselines).*
10. *(resolved in step 5, see Resolved)*
11. *(resolved in step 5, see Resolved)*
12. **The auto threshold formula uses test data** (legacy cosine path only). Remove it or calibrate
    without test data. *Step 6.*
13. **Single seed so far.** *Step 9 (multi-seed matrix runner).*
19. **`routing/hit_rate` is misleading when contexts mix phases.** A hit means "routed to a context
    the phase was trained into", so a catch-all context that received uploads from every phase
    makes every route a hit. Seen in `trained_signature` (metrics_check2): hit rate 1.0, all 50
    test vehicles routed to context 0, routed accuracy 0.16 vs oracle 0.48. Add context purity
    (share of a context's uploads from its dominant phase) and a strict hit (routed to the context
    holding most of that phase's uploads). *Step 6.*

### Experimental setup
14. **The scheduler is a no-op** with 5 vehicles and 5 workers (every vehicle is always in flight).
    Scheduler ablations need pools larger than the worker count. *Step 7.*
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

## Planned housekeeping
18. **Publish-ready repository** (*step 12*, after the experiments so nothing still in use is
    removed): delete what we no longer need (`legacy/`, diagnostic scripts and suites, old run
    outputs and logs, dead configs), remove outdated documentation, and write real documentation
    (README with setup and quick start, architecture of the method, configuration and preset
    reference, metrics (METRICS.md), how to reproduce every table and figure).

## Resolved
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
