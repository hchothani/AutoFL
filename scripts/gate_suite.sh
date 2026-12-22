#!/usr/bin/env bash
# Gate runs: full 5-phase async runs of benchmark_24 configs with the framework defaults.
#   scripts/gate_suite.sh <group> <config glob> [extra key=value ...]
# Logs to W&B autofl-hdev-test/<group>; stdout per run in logs/<group>/.
set -u
cd "$(dirname "$0")/.."
export TORCH_HOME="${TORCH_HOME:-$PWD/.torch}"
GROUP=$1; GLOB=$2; shift 2
mkdir -p logs/$GROUP
for f in $GLOB; do
  n=$(basename $f .yaml)
  echo "=== $n $(date +%H:%M:%S)"
  python -u main.py --config-path $(dirname $f) --config-name $n \
    wb.project=autofl-hdev-test wb.group=$GROUP asynchronous.eval_interval=30 "$@" > logs/$GROUP/$n.log 2>&1
  grep -E "^\[Final\]|final_accuracy|Traceback" logs/$GROUP/$n.log | head -3
done
echo "GATE_DONE $GROUP"
