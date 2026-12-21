#!/bin/bash
#SBATCH --job-name=country_probe_nocountry_8b
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/country_probe_nocountry_8b_instruct.%j.out
#SBATCH --error=slurm/country_probe_nocountry_8b_instruct.%j.err

# Control for the full country-identity probe: same 23,032 BLEnD questions
# and probe, but with the country stripped from the question (nocountry
# condition). Measures how much country identity is decodable at "Answer:"
# without the country name itself. Strata still come from the named-condition
# behavioral outcome.
#
# The hidden-state cache (~6.6 GB) lives on scratch:
# outputs/probing/hidden_states/8b_instruct_nocountry_country_identity is a
# symlink to the same path under /fs/nexus-scratch/$USER. Create it before
# submitting if it doesn't exist. Extraction (~10 min) is resumable; training
# (~10 min) is not.
#
# Submit with: sbatch slurm/country_probe_nocountry_8b_instruct_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

echo "[country_probe_nocountry] extracting nocountry base-prompt hidden states"
python -m probing.extract_country_probe --model-size 8b_instruct --prompt-condition nocountry

echo "[country_probe_nocountry] training country-identity probe"
python -m probing.train_country_probe --model-size 8b_instruct --prompt-condition nocountry
