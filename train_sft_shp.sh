
#!/bin/bash
set -euo pipefail

REPO_DIR="/home/renku/work/rl_drDPO"
OUTPUT_DIR="$REPO_DIR/output"
RUN_DIR="$OUTPUT_DIR/shp_sft_pythia14"

DATE=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="$OUTPUT_DIR/logs"
LOG_FILE="$LOG_DIR/shp_sft_pythia14_${DATE}.out"

# Create output directories
mkdir -p "$LOG_DIR" "$RUN_DIR" "$OUTPUT_DIR/hydra"

# Run from output directory
cd "$OUTPUT_DIR"

# WandB offline mode
export WANDB_MODE=offline
export WANDB_DIR="$OUTPUT_DIR"

# Redirect stdout and stderr to both console and log file
exec > >(tee -a "$LOG_FILE") 2>&1

# Report exit status, including failures
trap 'status=$?; echo "Training exited with code $status at $(date)"' EXIT

echo "========================================"
echo "Training started: $(date)"
echo "Working directory: $(pwd)"
echo "Python executable: $(which python)"
echo "Log file: $LOG_FILE"
echo "========================================"

# Environment diagnostics
python -m pip show setuptools accelerate peft tensor-parallel || true

echo "Starting SFT training..."

echo "Testing log persistence..."

echo "test from job $(date)" > "$OUTPUT_DIR/storage_test.txt"

ls -lah "$LOG_DIR"
ls -lah "$OUTPUT_DIR/storage_test.txt"

df -h "$OUTPUT_DIR"
findmnt -T "$OUTPUT_DIR" || true


python -u "$REPO_DIR/train.py" \
    model=pythia14 \
    'datasets=[shp-local]' \
    loss=sft \
    exp_name=shp_sft_pythia14 \
    local_run_dir="$RUN_DIR" \
    "hydra.run.dir=$OUTPUT_DIR/hydra" \
    hydra.job.chdir=false \
    batch_size=4 \
    gradient_accumulation_steps=4 \
    eval_batch_size=1 \
    do_first_eval=false \
    trainer=FSDPTrainer \
    sample_during_eval=false \
    model.fsdp_policy_mp=bfloat16 \
    activation_checkpointing=true \
    wandb.enabled=true

echo "========================================"
echo "Training completed successfully: $(date)"
echo "========================================"
