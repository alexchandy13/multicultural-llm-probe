#!/bin/bash
#SBATCH --job-name=country_probe_full_8b
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/country_probe_full_8b_instruct_scav.%j.out
#SBATCH --error=slurm/country_probe_full_8b_instruct_scav.%j.err

# Full (~23k-question) run of the country-identity probe for
# Llama-3.1-8B-Instruct. Same as country_probe_pilot_8b_instruct_job.sh minus
# --subset 500.
#
# The hidden-state cache (~6.6 GB) is too big for the 30 GB home quota, so
# outputs/probing/hidden_states/8b_instruct_named_country_identity is a
# symlink to the same path under /fs/nexus-scratch/$USER. Create it before
# submitting if it doesn't exist. Extraction is resumable: if the job dies,
# resubmit and it picks up from progress.json.
#
# Scavenger copy of country_probe_full_8b_instruct_job.sh (preemptible;
# requeues and resumes extraction). Never let it run alongside the clip job:
# both write the same hidden-state cache. If both are queued, cancel the
# other as soon as one starts running.
#
# Submit with: sbatch slurm/country_probe_full_8b_instruct_scav_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

pip install -q -r requirements.txt

echo "[country_probe_full] extracting named-condition base-prompt hidden states"
python -m probing.extract_country_probe --model-size 8b_instruct

echo "[country_probe_full] training country-identity probe"
python -m probing.train_country_probe --model-size 8b_instruct
