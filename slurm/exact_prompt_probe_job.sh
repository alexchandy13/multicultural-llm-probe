#!/bin/bash
#SBATCH --job-name=exact_prompt_probe
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/exact_prompt_probe.%j.out
#SBATCH --error=slurm/exact_prompt_probe.%j.err

# Country probe on the exact behavioural BLEnD prompts (neutral few-shot prefix,
# read at the scoring position), plus no-country controls
# (probing/exact_prompt_probe.py). One model per job; resumes if rerun.
#
# Submit with: sbatch slurm/exact_prompt_probe_job.sh 8b_instruct
#              sbatch slurm/exact_prompt_probe_job.sh qwen35_instruct

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

M=${1:?model size}
echo "[$M] exact-prompt probe"
python -m probing.exact_prompt_probe --model-size $M
