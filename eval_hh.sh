#!/bin/bash
# Usage: bash eval_hh.sh <sft_run_dir_or_policy.pt> <trained_policy.pt> {dpo|drdpo} [Hydra overrides...]
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo 'Usage: bash eval_hh.sh <sft_run_dir_or_policy.pt> <trained_policy.pt> {dpo|drdpo} [Hydra overrides...]' >&2
    exit 2
fi
sft="$1"; policy="$2"; loss="$3"; shift 3
if [[ -d "$sft" ]]; then
    if [[ -s "$sft/LATEST/policy.pt" ]]; then
        sft="$sft/LATEST/policy.pt"
    else
        echo 'No LATEST/policy.pt found. Pass the exact SFT policy.pt path.' >&2
        exit 1
    fi
fi
if [[ ! -f "$sft" || ! -s "$sft" || ! -f "$policy" || ! -s "$policy" ]]; then
    echo 'Both SFT and trained policy checkpoints must be existing nonempty files.' >&2
    exit 1
fi
sft=$(realpath "$sft")
policy=$(realpath "$policy")
case "$loss" in
    dpo) loss_args=(loss.mode_loss=mean) ;;
    drdpo) loss_args=(loss.mode_loss=DrDPO loss.mode_weight=1.0) ;;
    *) echo 'Choose dpo or drdpo.' >&2; exit 2 ;;
esac
cd "$(dirname "$0")"
exp_name="hh_eval_${loss}_pythia28"
output_dir="${EVAL_OUTPUT_DIR:-$(cd .. && pwd)/gdrive-output}"
mkdir -p "$output_dir"
output_dir=$(realpath "$output_dir")
run_dir=$(mktemp -d "$output_dir/${exp_name}_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
echo "SFT reference: $sft"
echo "Evaluated policy: $policy"
echo "Evaluation directory: $run_dir"

python -u train.py \
    model=pythia28 "model.archive=$sft" \
    'datasets=[hh_pairwise_noise]' noise_rate=0.0 \
    loss=dpo loss.beta=0.1 "${loss_args[@]}" \
    batch_size=8 gradient_accumulation_steps=4 eval_batch_size=8 \
    trainer=BasicTrainer activation_checkpointing=false \
    n_eval_examples=null eval_every=null do_first_eval=false do_final_eval=true \
    wandb.enabled=false save_every=null \
    "$@" \
    "+eval_policy_archive=$policy" \
    precompute_reference_logps=false sample_during_eval=false \
    "exp_name=$exp_name" "local_run_dir=$run_dir" \
    "hydra.run.dir=$run_dir/hydra" hydra.job.chdir=false \
    2>&1 | tee "$run_dir/eval.log"
