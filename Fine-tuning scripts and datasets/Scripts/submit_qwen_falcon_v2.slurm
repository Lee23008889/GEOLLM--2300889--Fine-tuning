#!/bin/bash
#SBATCH --job-name=qwen3_1.7B_thinking_lora
#SBATCH --partition=gpu_l40s
#SBATCH -A scwf00138_e_ricketts_136
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=0-0:30:00
#SBATCH --output=/shared/home1/c.c23008889/qwen3_falcon/logs/%x-%j.out
#SBATCH --error=/shared/home1/c.c23008889/qwen3_falcon/logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=LeeTY1@cardiff.ac.uk


set -euo pipefail

export PROJECT_DIR=/shared/home1/c.c23008889/qwen3_falcon
export CSV_PATH="$PROJECT_DIR/EN3300_Train_v8_descriptive_reference.csv"
export OUTPUT_DIR="$PROJECT_DIR/outputs/qwen3_1.7B_instruct_lora_v5_keyword_correctness_r32_a64"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"

export MAX_SEQ_LENGTH=1536
export LORA_RANK=32
export LORA_ALPHA=64
export LORA_DROPOUT=0.05
export PER_DEVICE_TRAIN_BATCH_SIZE=4
export PER_DEVICE_EVAL_BATCH_SIZE=4
export GRADIENT_ACCUMULATION_STEPS=4
export NUM_TRAIN_EPOCHS=14
export LEARNING_RATE=1.0e-5

mkdir -p "$PROJECT_DIR/logs" "$PROJECT_DIR/outputs" "$HF_HOME"
cd "$PROJECT_DIR"

module purge
module load Python/3.11.5-GCCcore-13.2.0
source "$PROJECT_DIR/.venv/bin/activate"

which python
python --version

python Qwen3-1.7B-instruct_falcon_V3_keyword_correctness.py
