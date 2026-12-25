#!/usr/bin/env bash
# Smoke run of every ablation preset on one experiment config (checks they run end to end; NOT the
# isolation study). scripts/preset_smoke.sh <group> <config yaml> <seconds> [preset[,preset] ...]
# Extra key=value overrides for every run: EXTRA="resources.num_gpus=0 ..." scripts/preset_smoke.sh ...
# Logs to W&B autofl-hdev-test/<group>; stdout per preset in logs/<group>/<preset>.log.
set -u
cd "$(dirname "$0")/.."
export TORCH_HOME="${TORCH_HOME:-$PWD/.torch}"
GROUP=$1; CFG=$2; SECS=$3; shift 3
PRESETS=${@:-full no_context no_lora fedasync no_bn_recal scratch trained_signature trained_signature,no_prototype_norm cosine_rule no_compression random_scheduler lora_product sync_fedavg}
mkdir -p logs/$GROUP
for p in $PRESETS; do
  echo "=== $p $(date +%H:%M:%S)"
  python -u main.py --config-path $(dirname $CFG) --config-name $(basename $CFG .yaml) --preset $p \
    wb.project=autofl-hdev-test wb.group=$GROUP asynchronous.total_train_time=$SECS \
    asynchronous.eval_interval=30 synchronous.num_rounds=5 ${EXTRA:-} > logs/$GROUP/$p.log 2>&1
  grep -E "final_accuracy|Traceback|Error" logs/$GROUP/$p.log | head -3
done
echo "SMOKE_DONE $GROUP"
