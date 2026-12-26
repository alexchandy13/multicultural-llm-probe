#!/bin/bash
#SBATCH --job-name=diag_default
#SBATCH --partition=clip
#SBATCH --account=clip
#SBATCH --qos=medium
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/diagnose_default_class.%j.out
#SBATCH --error=slurm/diagnose_default_class.%j.err

# CPU only: why the country probe calls MMLU prompts "US"
# (probing/diagnose_default_class.py). Needs the exact-prompt caches.
# Submit with: sbatch slurm/diagnose_default_class_job.sh 8b_instruct [qwen35_instruct]

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm
for M in "$@"; do
    echo "[$M] diagnose default class"
    python -m probing.diagnose_default_class --model-size $M
done
