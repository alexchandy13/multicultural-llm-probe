#!/bin/bash
#SBATCH --job-name=candidate_exact_probe
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/candidate_exact_probe.%j.out
#SBATCH --error=slurm/candidate_exact_probe.%j.err

# Candidate-level probe on the exact behavioural BLEnD prompts
# (probing/candidate_exact_probe.py): does the state favour the right option
# when the model picks a wrong one? One model per job; resumes if rerun.
#
# Submit with: sbatch slurm/candidate_exact_probe_job.sh 8b_instruct
#              sbatch slurm/candidate_exact_probe_job.sh qwen35_instruct

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

M=${1:?model size}
echo "[$M] candidate probe"
python -m probing.candidate_exact_probe --model-size $M
