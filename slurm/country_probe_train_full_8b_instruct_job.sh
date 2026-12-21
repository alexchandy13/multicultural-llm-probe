#!/bin/bash
#SBATCH --job-name=country_probe_train_8b
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/country_probe_train_full_8b_instruct.%j.out
#SBATCH --error=slurm/country_probe_train_full_8b_instruct.%j.err

# Training-only step of the full (23,032-question) country-identity probe for
# Llama-3.1-8B-Instruct, for both the named and nocountry caches. CPU-only:
# reads the hidden-state caches written by country_probe_full_8b_instruct_job.sh
# and country_probe_nocountry_8b_instruct_job.sh (symlinked to scratch under
# outputs/probing/hidden_states/), which must be complete. Train/dev/test is
# grouped by BLEnD question ID. Named training took ~8 min on 8 CPUs.
#
# Submit with: sbatch slurm/country_probe_train_full_8b_instruct_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

for cond in named nocountry; do
    echo "[country_probe_train_full] training country-identity probe ($cond)"
    python -m probing.train_country_probe --model-size 8b_instruct --prompt-condition "$cond"
done
