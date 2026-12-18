#!/bin/bash
#SBATCH --job-name=blend_default_tests
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --requeue
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=slurm/blend_default_tests_8b_instruct.%j.out
#SBATCH --error=slurm/blend_default_tests_8b_instruct.%j.err

# Behavioral "knows but defaults to US/UK" tests on BLEnD for Llama-3.1-8B-Instruct
# (swap out the US/UK option, control swap, reverse attribution, three country cues).
# Same settings as blend_base_8b_instruct_nfs_usprobe_raw.json: neutral few-shot,
# no chat template. ~9.6k questions x 7 scoring passes. Resumable: output is JSONL
# and a requeued run skips questions already written.
#
# Submit with: sbatch slurm/blend_default_tests_8b_instruct_scav_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

python -m evaluate.eval_blend_default_tests --condition base --model-size 8b_instruct --raw-prompt
python analysis/blend_default_tests.py outputs/behavioral/blend_defaulttests_base_8b_instruct_nfs_raw.jsonl
