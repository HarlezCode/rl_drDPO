
#!/bin/bash
set -euo pipefail

REPO_DIR="/home/renku/work/rl_drDPO"
OUTPUT_DIR="$REPO_DIR/output"
RUN_DIR="$OUTPUT_DIR/shp_sft_pythia14"
DATE=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$OUTPUT_DIR/logs/shp_sft_pythia14_${DATE}.out"

mkdir -p "$OUTPUT_DIR/logs" "$RUN_DIR" "$OUTPUT_DIR/hydra"

# Run from output/ so core dumps are written there
cd "$OUTPUT_DIR"
export WANDB_MODE=offline
export WANDB_DIR="$OUTPUT_DIR"

{
    echo "Training started: $(date)"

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
        

    echo "Training completed: $(date)"
} > "$LOG_FILE" 2>&1
