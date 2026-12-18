#!/bin/bash
#SBATCH --job-name=probing_pilot_8b_inst
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --requeue
#SBATCH --time=01:30:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/probing_pilot_8b_instruct.%j.out
#SBATCH --error=slurm/probing_pilot_8b_instruct.%j.err

# 500-question pilot of the hidden-state probing pipeline (probing/) for
# Llama-3.1-8B-Instruct: does the model's internal state know the
# correct-for-source-country BLEnD answer even when it picks a US/UK option?
#
# Caches hidden states for the named-country, country-free, and options-only
# prompt conditions, then trains the per-layer probes + controls on them.
# Review outputs/probing/results/8b_instruct_n500/summary.md before scaling
# this up to the full ~23k-question run.
#
# Submit with: sbatch slurm/probing_pilot_8b_instruct_scav_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

pip install -q -r requirements.txt

echo "[probing_pilot] extracting hidden states (named/nocountry/options_only)"
python -m probing.extract --model-size 8b_instruct --prompt-condition named --subset 500
python -m probing.extract --model-size 8b_instruct --prompt-condition nocountry --subset 500
python -m probing.extract --model-size 8b_instruct --prompt-condition options_only --subset 500

echo "[probing_pilot] training probes"
python -m probing.train_probe --model-size 8b_instruct --subset 500
