#!/bin/bash
#SBATCH --job-name=country_probe_pilot_8b
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/country_probe_pilot_8b_instruct.%j.out
#SBATCH --error=slurm/country_probe_pilot_8b_instruct.%j.err

# 500-question pilot of the country-identity probe for Llama-3.1-8B-Instruct:
# does the hidden state at "Answer:" (named condition, base prompt, no
# candidate appended) still linearly encode which country was named, even
# when the model's own named-condition answer is wrong and the wrong pick is
# US/UK-sourced? One hidden state per question (not per candidate), so this
# is ~1/4 the compute of one probing/extract.py condition run.
#
# Review outputs/probing/results/8b_instruct_n500_country_probe/summary.md
# before scaling this up to the full ~23k-question run (drop --subset 500).
#
# Submit with: sbatch slurm/country_probe_pilot_8b_instruct_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

pip install -q -r requirements.txt

echo "[country_probe_pilot] extracting named-condition base-prompt hidden states"
python -m probing.extract_country_probe --model-size 8b_instruct --subset 500

echo "[country_probe_pilot] training country-identity probe"
python -m probing.train_country_probe --model-size 8b_instruct --subset 500
