#!/bin/bash
#SBATCH --job-name=assumed_country_ctrl_8b
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/assumed_country_control_8b_instruct.%j.out
#SBATCH --error=slurm/assumed_country_control_8b_instruct.%j.err

# Control for the assumed-country probe: same named-trained probe applied to
# MMLU math/science prompts (no cultural content). ~2k prompts through the
# model (minutes), then 33 probe refits on CPU (~10 min). MMLU must already be
# in the HF cache (cais/mmlu).
#
# Submit with: sbatch slurm/assumed_country_control_8b_instruct_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

python -m probing.assumed_country_control --model-size 8b_instruct
