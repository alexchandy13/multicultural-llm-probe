#!/bin/bash
#SBATCH --job-name=assumed_country_8b
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --time=03:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/assumed_country_probe_8b_instruct.%j.out
#SBATCH --error=slurm/assumed_country_probe_8b_instruct.%j.err

# Fit the country probe on named prompts, apply it to nocountry hidden states.
# CPU-only; needs both full hidden-state caches. Saves each layer as it
# finishes, so resubmitting resumes.
#
# Submit with: sbatch slurm/assumed_country_probe_8b_instruct_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

python -m probing.assumed_country_probe --model-size 8b_instruct
