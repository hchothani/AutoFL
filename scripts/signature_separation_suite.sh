#!/usr/bin/env bash
# Signature separation over the benchmark_24 workloads (5 vehicles, iid + niid), with and without
# compression. JSON reports in outputs/signature_separation/.
set -u
cd "$(dirname "$0")/.."
export TORCH_HOME="${TORCH_HOME:-$PWD/.torch}"
B=config/experiments/benchmark_24
for m in resnet18 simple_cnn; do for w in cifar10 cifar100 gtsrb; do for s in iid niid; do
  for c in true false; do
    python -u scripts/signature_separation.py --exp $B/${m}_${w}_5c_${s}.yaml \
      context.prototype.compression.enabled=$c 2>&1 | grep "^\[sep\]"
  done
done; done; done
echo SEP_DONE
