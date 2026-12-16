#!/bin/bash
set -euo pipefail

# Usage:
# bash train_hh_sequential.sh <sft_run_dir> <noise_rate> [Hydra overrides...]

if [[ $# -lt 2 ]]; then
    echo "Usage: bash $0 <sft_run_dir> <noise_rate> [Hydra overrides...]" >&2
    exit 2
fi

sft_dir="$1"
noise_rate="$2"
shift 2

cd "$(dirname "$0")"

echo "===================================="
echo "Starting DPO training"
echo "Noise rate: $noise_rate"
echo "===================================="

bash train_dpo_hh.sh "$sft_dir" dpo "$noise_rate" "$@"

echo "===================================="
echo "DPO completed successfully"
echo "Starting Dr. DPO training"
echo "===================================="

bash train_dpo_hh.sh "$sft_dir" drdpo "$noise_rate" "$@"

echo "===================================="
echo "Both experiments completed!"
echo "===================================="