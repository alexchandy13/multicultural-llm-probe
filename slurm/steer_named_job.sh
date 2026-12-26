#!/bin/bash
#SBATCH --job-name=steer_named
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/steer_named.%j.out
#SBATCH --error=slurm/steer_named.%j.err

# Steering named BLEnD MCQ prompts with no-country-derived vectors
# (probing/steer_named.py). Needs the exact_prompt caches.
#
# Submit with: sbatch slurm/steer_named_job.sh 8b_instruct
#              sbatch slurm/steer_named_job.sh qwen35_instruct

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

M=${1:?model size}
echo "[$M] steer named"
python -m probing.steer_named --model-size $M
