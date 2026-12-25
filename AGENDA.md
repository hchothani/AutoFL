# AutoFL: open questions (running agenda)

Unresolved decisions and known weaknesses, kept up to date as we work through the roadmap.
Each item says where it is resolved. Close an item by moving it to "Resolved" with the outcome.

## Open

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
8. **Headline metric**: routed (prototype, deployment-faithful) is primary; oracle needs phase
   labels and is only an upper bound. Confirm for the paper.
9. **Test-time BN re-estimation** on each 200-sample test chunk is applied to our method; baselines
   must get exactly the same treatment. The sync runner's central evaluation does not do it yet.
   *Step 8 (sync), step 11 (baselines).*
10. **Wall-clock asynchrony**: staleness depends on real time and GPU sharing (two concurrent runs
    change results). *Step 5 (simulated clock / update budget).*
11. **Signatures are precomputed** per (vehicle, phase) and not charged to the clock: a documented
    simulation shortcut. Their cost should be counted. *Step 5/6.*
12. **The auto threshold formula uses test data** (legacy cosine path only). Remove it or calibrate
    without test data. *Step 6.*
13. **Single seed so far.** *Step 9 (multi-seed matrix runner).*

### Experimental setup
14. **The scheduler is a no-op** with 5 vehicles and 5 workers (every vehicle is always in flight).
    Scheduler ablations need pools larger than the worker count. *Step 7.*
15. **SimpleCNN is weak on CIFAR-100** (0.17-0.36): a capacity limit. Decide whether to keep it as
    a "small model" axis or drop it.
16. **Preset constants that are choices**: `fedasync` base.mixing_alpha 0.6 (believed to be the
    FedAsync paper's setting, unverified; tune in step 11); `cosine_rule` threshold 0.35 (the old
    auto value).
17. **Sync runner** is plain FedAvg with legacy logged-only contexts. *Step 8.*

## Planned housekeeping
18. **Publish-ready repository** (*step 12*, after the experiments so nothing still in use is
    removed): delete what we no longer need (`legacy/`, diagnostic scripts and suites, old run
    outputs and logs, dead configs), remove outdated documentation, and write real documentation
    (README with setup and quick start, architecture of the method, configuration and preset
    reference, metrics (METRICS.md), how to reproduce every table and figure).

## Resolved
- ResNet did not learn: averaged BN statistics + slow base. Fixed by BN re-estimation on arrival +
  ImageNet initialisation (d474553).
- Context detection from trained-model signatures fails: replaced by a fixed encoder + t^2 rule,
  k = 4 for every setup (834f351); iid exact on all 12 setups.
- Placement of niid merging: step 7b (agreed 2026-12-23).
