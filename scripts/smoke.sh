#!/usr/bin/env bash
# Short end-to-end runs of the real pipeline (W&B off). Use after every change to the runners.
#   bash scripts/smoke.sh            # async + sync on simple_cnn / cifar10
#   bash scripts/smoke.sh async      # one mode only
set -euo pipefail
cd "$(dirname "$0")/.."

MODES=${1:-"async sync"}
COMMON=(wb.mode=disabled scenario.num_phases=2 scenario.num_vehicles=3 client.local_epochs=1
        context.threshold=0.35 logging.output_root=outputs/smoke)

for mode in $MODES; do
  echo "================ smoke: $mode ================"
  if [ "$mode" = "async" ]; then
    python -u main.py mode=async "${COMMON[@]}" asynchronous.budget=60 \
      asynchronous.eval_every=15 asynchronous.max_workers=2
  else
    python -u main.py mode=sync "${COMMON[@]}" asynchronous.budget=60 asynchronous.eval_every=15 asynchronous.max_workers=2
  fi
done

echo "================ config rejection check ================"
if python main.py async.enabled=true wb.mode=disabled 2>/dev/null; then
  echo "FAIL: legacy key was accepted"; exit 1
else
  echo "ok: legacy key rejected"
fi
echo "Smoke tests passed. Run outputs: outputs/smoke/"
