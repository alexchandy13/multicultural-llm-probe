#!/bin/bash
#SBATCH --job-name=blend_saq
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/blend_saq.%j.out
#SBATCH --error=slurm/blend_saq.%j.err

# Open-ended BLEnD (evaluate/eval_blend_saq.py): Llama-3.1-8B-Instruct and
# Qwen3.5-9B answer the held-out short-answer questions in English and in the
# local language, with and without the country; Gemma-4-12B-it judges which
# countries' human answers each answer matches. A6000 for the 12B judge.
# Every stage resumes if rerun. Never let the clip and scavenger copies run together.
#
# Submit with: sbatch slurm/blend_saq_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

for M in 8b_instruct qwen35_instruct; do
    python -m evaluate.eval_blend_saq generate --model-size $M --batch-size 32
done
for M in 8b_instruct qwen35_instruct; do
    python -m evaluate.eval_blend_saq judge --model-size $M --batch-size 16
    python -m evaluate.eval_blend_saq analyse --model-size $M
done
