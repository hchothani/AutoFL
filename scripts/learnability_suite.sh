#!/usr/bin/env bash
# E1-E6 learnability diagnostics on phase 0 (see scripts/learnability.py). Logs to W&B
# autofl-hdev-test / group learnability, JSON summaries to outputs/learnability/.
set -u
cd "$(dirname "$0")/.."
export TORCH_HOME="${TORCH_HOME:-$PWD/.torch}"   # pretrained weights cached inside the repo folder
B=config/experiments/benchmark_24
R=$B/resnet18_cifar10_5c_iid.yaml
S=$B/simple_cnn_cifar10_5c_iid.yaml
U=${UPDATES:-60}
run() { echo "=================== $1"; python -u scripts/learnability.py --wandb --name "$@" 2>&1 | grep -v Warning; }

run E0_simplecnn_bank      --mode bank     --exp $S --updates $U context.threshold=10
run E1_local               --mode local    --exp $R --updates 20
run E2_fedasync            --mode fedasync --exp $R --updates $U --alpha 0.9
run E3a_bank_base0.1       --mode bank     --exp $R --updates $U context.threshold=10
run E3b_bank_base0.5       --mode bank     --exp $R --updates $U context.threshold=10 base.mixing_alpha=0.5
run E3c_bank_base0.9       --mode bank     --exp $R --updates $U context.threshold=10 base.mixing_alpha=0.9
run E4a_bank_nolora        --mode bank     --exp $R --updates $U context.threshold=10 adapters.lora.enabled=false
run E4b_bank_loraproduct   --mode bank     --exp $R --updates $U context.threshold=10 --lora-agg product
run E6a_pretrained_local   --mode local    --exp $R --updates 10 model.name=resnet18_imagenet
run E6b_pretrained_fedasync --mode fedasync --exp $R --updates $U --alpha 0.9 model.name=resnet18_imagenet
run E6c_pretrained_bank    --mode bank     --exp $R --updates $U context.threshold=10 model.name=resnet18_imagenet
echo SUITE_DONE
