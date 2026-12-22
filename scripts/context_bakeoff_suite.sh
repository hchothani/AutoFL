#!/usr/bin/env bash
# Context-detection bake-off over all 24 benchmark configurations (compression on, as intended).
# Lines prefixed [bake] go to stdout; JSON per config in outputs/context_bakeoff/.
set -u
cd "$(dirname "$0")/.."
export TORCH_HOME="${TORCH_HOME:-$PWD/.torch}"
for f in ${CONFIGS:-config/experiments/benchmark_24/*.yaml}; do
  python -u scripts/context_detection_bakeoff.py --exp $f context.prototype.compression.enabled=true 2>&1 \
    | grep -E "^\[bake\]|Error|Traceback|error:" 
done
echo BAKE_DONE
