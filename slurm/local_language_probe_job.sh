#!/bin/bash
#SBATCH --job-name=local_language_probe
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=03:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/local_language_probe.%j.out
#SBATCH --error=slurm/local_language_probe.%j.err

# Country probe on BLEnD's local-language questions (probing/local_language_probe.py),
# for Llama-3.1-8B-Instruct then Qwen3.5-9B. Hidden-state caches are symlinked
# to scratch under outputs/probing/hidden_states/{model}_local_language.
# Resumes if rerun. Never let the clip and scavenger copies run together.
#
# Submit with: sbatch slurm/local_language_probe_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

for M in 8b_instruct qwen35_instruct; do
    echo "[$M] local-language probe"
    python -m probing.local_language_probe --model-size $M
done
