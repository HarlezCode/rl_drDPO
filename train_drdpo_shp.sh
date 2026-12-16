#!/bin/bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash train_dpo_shp.sh {0.0|0.3} {smoke|full} [Hydra overrides...]" >&2
    exit 2
fi

noise_rate="$1"
mode="$2"
shift 2

case "$noise_rate" in
    0.0|0.3) ;;
    *) echo "Choose noise rate 0.0 or 0.3." >&2; exit 2 ;;
esac

case "$mode" in
    smoke) limits=(n_examples=16 n_eval_examples=8 debug=true) ;;
    full) limits=(n_eval_examples=null) ;;
    *) echo "Choose mode smoke or full." >&2; exit 2 ;;
esac

cd "$(dirname "$0")"
checkpoint="$PWD/output/shp_sft_pythia14/LATEST/policy.pt"
if [[ ! -s "$checkpoint" ]]; then
    echo "SFT checkpoint not found: $checkpoint" >&2
    exit 1
fi

exp_name="shp_drdpo_pythia14_${noise_rate}_${mode}"
mkdir -p output
run_dir=$(mktemp -d "$PWD/output/${exp_name}_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
echo "Run directory: $run_dir"

python -u train.py \
    model=pythia14 "model.archive=$checkpoint" \
    'datasets=[shp-local]' loss=dpo loss.beta=0.1 loss.mode_loss=DrDPO seed=2 "noise_rate=$noise_rate" \
    trainer=BasicTrainer activation_checkpointing=true \
    precompute_reference_logps=true \
    batch_size=4 gradient_accumulation_steps=2 eval_batch_size=1 \
    do_first_eval=false eval_every=null do_final_eval=true \
    sample_during_eval=false wandb.enabled=false save_every=50000 \
    "${limits[@]}" "$@" \
    "exp_name=$exp_name" "local_run_dir=$run_dir" \
    "hydra.run.dir=$run_dir/hydra" hydra.job.chdir=false \
    2>&1 | tee "$run_dir/train.log"
