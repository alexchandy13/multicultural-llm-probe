#!/bin/bash
#SBATCH --job-name=steer_named
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --requeue
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/steer_named_scav.%j.out
#SBATCH --error=slurm/steer_named_scav.%j.err

# Steering named BLEnD MCQ prompts with no-country-derived vectors
# (probing/steer_named.py). Needs the exact_prompt caches. Scavenger copy:
# writes to {model}_steer_named_scav and resumes after preemption.
#
# Submit with: sbatch slurm/steer_named_scav_job.sh 8b_instruct
#              sbatch slurm/steer_named_scav_job.sh qwen35_instruct

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

M=${1:?model size}
echo "[$M] steer named"
python -m probing.steer_named --model-size $M --out-suffix _scav
