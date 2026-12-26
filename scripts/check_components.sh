#!/bin/bash
# Component check (AGENDA 1, 22): full vs no_context vs no_lora, 3 seeds, full budget.
#   tier 1: ResNet-18 CIFAR-10   class-IL | recurring domain-IL sev 3 | sev 5
#   tier 2: ResNet-18 CIFAR-100  class-IL | recurring domain-IL sev 5
#   length: full vs no_context, CIFAR-10 domain-IL sev 5, 1800 s, seed 0
# PAR runs at a time (default 2; the GPU is saturated by one, so the gain is small). Results do not depend on it (simulated clock, cached cost profiles);
# missing cost profiles are measured first, alone. Summary: scripts/aggregate_components.py
set -u
cd "$(dirname "$0")/.."
GROUP=${GROUP:-component_check}
PAR=${PAR:-2}
LOG=logs/$GROUP; mkdir -p $LOG
# Evaluate at phase ends only (budget/5): the check uses final and phase-end metrics, and in the
# simulated clock evaluations never affect training, so results are identical to eval_every=30.
COMMON="wb.project=autofl-hdev-test wb.group=$GROUP asynchronous.eval_every=180"
CIL="--config-path config/experiments/benchmark_24 --config-name resnet18_cifar10_5c_iid"
DIL="--config-path config/experiments/scenarios --config-name resnet18_cifar10_recurring_domain_il"

jobs_file=$LOG/jobs.txt; : > $jobs_file
add() { echo "$*" >> $jobs_file; }   # name | args
# Order: seed, then condition, then preset, so each condition's comparison completes early
for seed in 0 1 2; do
  for p in full no_context no_lora; do add "c10_cil_${p}_s$seed|$CIL --preset $p seed=$seed"; done
  for p in full no_context no_lora; do add "c10_dil5_${p}_s$seed|$DIL --preset $p seed=$seed scenario.severity=5"; done
  for p in full no_context no_lora; do add "c10_dil3_${p}_s$seed|$DIL --preset $p seed=$seed scenario.severity=3"; done
  for p in full no_context no_lora; do add "c100_cil_${p}_s$seed|$CIL --preset $p seed=$seed scenario.workload=cifar100"; done
  for p in full no_context no_lora; do add "c100_dil5_${p}_s$seed|$DIL --preset $p seed=$seed scenario.severity=5 scenario.workload=cifar100"; done
done
for p in full no_context; do
  add "c10_dil5_long_${p}_s0|$DIL --preset $p seed=0 scenario.severity=5 asynchronous.budget=1800"
done

run_one() {
  name=${1%%|*}; args=${1#*|}
  [ -f $LOG/$name.done ] && return 0          # resumable
  timeout 3600 python -u main.py $args $COMMON > $LOG/$name.log 2>&1
  echo "$name rc=$?" | tee -a $LOG/status.txt
  touch $LOG/$name.done
}
export -f run_one; export LOG COMMON

# cost profiles not cached yet: measure each alone (a 10 s run of that configuration)
python -u main.py $CIL --preset no_lora seed=0 scenario.workload=cifar100 asynchronous.budget=10 \
  wb.mode=disabled > $LOG/profile_c100_nolora.log 2>&1
echo "profiles ready" | tee -a $LOG/status.txt

tr '\n' '\0' < $jobs_file | xargs -0 -P $PAR -I{} bash -c 'run_one "$@"' _ {}
echo ALLDONE | tee -a $LOG/status.txt
