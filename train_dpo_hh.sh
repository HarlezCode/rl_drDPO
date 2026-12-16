#!/bin/bash
# DPO / Dr. DPO on Anthropic HH with flipped labels, from an existing Pythia-2.8B SFT run.
# Usage: bash train_hh.sh <sft_run_dir> {dpo|drdpo} <noise_rate> [Hydra overrides...]
#   e.g. bash train_hh.sh /path/to/hh_sft_pythia28 drdpo 0.4
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: bash train_hh.sh <sft_run_dir> {dpo|drdpo} <noise_rate> [Hydra overrides...]" >&2
    exit 2
fi
sft_dir="$(cd "$1" && pwd)"; loss="$2"; noise_rate="$3"; shift 3

case "$loss" in
    dpo)   loss_args=(loss.mode_loss=mean) ;;
    drdpo) loss_args=(loss.mode_loss=DrDPO loss.mode_weight=1.0) ;;
    *) echo "Choose loss dpo or drdpo." >&2; exit 2 ;;
esac

# Accept LATEST/ or any other subfolder holding policy.pt (e.g. a misspelled LASTEST/).
checkpoint="$sft_dir/LATEST/policy.pt"
if [[ ! -s "$checkpoint" ]]; then
    checkpoint=$(find "$sft_dir" -maxdepth 2 -name policy.pt | head -n 1)
fi
if [[ -z "$checkpoint" || ! -s "$checkpoint" ]]; then
    echo "No policy.pt found under $sft_dir" >&2
    exit 1
fi
echo "SFT checkpoint: $checkpoint"
if [[ -f "$sft_dir/config.yaml" ]] && ! grep -q "pythia-2.8b" "$sft_dir/config.yaml"; then
    echo "Warning: $sft_dir/config.yaml does not mention pythia-2.8b" >&2
fi

# cd "$(dirname "$0")"
# exp_name="hh_${loss}_pythia28_${noise_rate}"
# mkdir -p output
# run_dir=$(mktemp -d "$PWD/output/${exp_name}_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
# echo "Run directory: $run_dir"

cd "$(dirname "$0")"
exp_name="hh_${loss}_pythia28_${noise_rate}"

output_dir="$(cd .. && pwd)/gdrive-output"
mkdir -p "$output_dir"

run_dir=$(mktemp -d \
    "$output_dir/${exp_name}_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
echo "Run directory: $run_dir"



python -u train.py \
    model=pythia28 "model.archive=$checkpoint" seed=2 \
    'datasets=[hh_pairwise_noise]' "noise_rate=$noise_rate" \
    loss=dpo loss.beta=0.1 "${loss_args[@]}" \
    batch_size=8 gradient_accumulation_steps=4 eval_batch_size=8 \
    trainer=BasicTrainer activation_checkpointing=true precompute_reference_logps=true \
    n_examples=40000 \
    n_eval_examples=null eval_every=null do_first_eval=false do_final_eval=true \
    sample_during_eval=false wandb.enabled=false save_every=20000 \
    "$@" \
    "exp_name=$exp_name" "local_run_dir=$run_dir" \
    "hydra.run.dir=$run_dir/hydra" hydra.job.chdir=false \
    2>&1 | tee "$run_dir/train.log"
