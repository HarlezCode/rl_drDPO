#!/bin/bash
set -euo pipefail

# Create log directory
mkdir -p output/logs

# Run SFT training and save stdout + stderr
python -u train.py \
    model=pythia14 \
    'datasets=[shp-local]' \
    loss=sft \
    local_run_dir=output/shp_sft_pythia14 \
    exp_name=shp_sft_pythia14 \
    gradient_accumulation_steps=2 \
    batch_size=64 \
    eval_batch_size=32 \
    trainer=FSDPTrainer \
    sample_during_eval=false \
    model.fsdp_policy_mp=bfloat16 \
    > output/logs/shp_sft_pythia14.out 2>&1
