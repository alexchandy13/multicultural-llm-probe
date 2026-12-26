#!/bin/bash
#SBATCH --job-name=named_err_def
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/named_error_vs_default.%j.out
#SBATCH --error=slurm/named_error_vs_default.%j.err

# CPU only: named-condition errors vs. the no-country state reading US
# (probing/named_error_vs_default.py). Needs the exact-prompt caches.
# Submit with: sbatch slurm/named_error_vs_default_job.sh 8b_instruct [qwen35_instruct]

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm
for M in "$@"; do
    echo "[$M] named error vs default"
    python -m probing.named_error_vs_default --model-size $M
done
