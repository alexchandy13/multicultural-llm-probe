#!/bin/bash
#SBATCH --job-name=blend_threeway
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --requeue
#SBATCH --time=05:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-6
#SBATCH --output=slurm/blend_threeway.%A_%a.out
#SBATCH --error=slurm/blend_threeway.%A_%a.err

# Inputs for analysis/blend_threeway_compare.py (original vs. country removed vs.
# US/UK option swapped) for the instruct models other than Llama-3.1-8B-Instruct,
# which already has both files.
#
#   tasks 0-3  US/UK default tests (incl. the swaps), evaluate/eval_blend_default_tests.py
#   tasks 4-6  BLEnD with the country removed, evaluate/eval_blend.py --no-country
#              (Tulu-3-DPO already has blend_tulu3_dpo_8b_nfs_nocountry_raw.json)
#
# Same settings as the Llama run: raw prompt (no chat template), neutral few-shot,
# bf16. One 24 GB A5000 holds the 7-9B models; Gemma-4-12B (~24 GB of weights)
# needs two, which device_map="auto" splits across. A6000s are the busiest
# scavenger cards, so the Gemma tasks (0 and 4) go in as a separate submission.
# Default tests are resumable (JSONL, skips finished MCQIDs); the no-country task
# skips itself if its output already exists.
#
# Submit with:
#   sbatch --array=1-3,5-6 slurm/blend_threeway_other_models_scav_job.sh
#   sbatch --array=0,4 --gres=gpu:rtxa5000:2 slurm/blend_threeway_other_models_scav_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm

MODELS=(gemma4_instruct olmo3_instruct qwen35_instruct 8b)
CONDS=(base            offshelf       offshelf        tulu3_dpo)

T=$SLURM_ARRAY_TASK_ID
if (( T < 4 )); then
    MODEL=${MODELS[$T]}; COND=${CONDS[$T]}
    echo "[threeway] default tests condition=$COND model=$MODEL"
    python -m evaluate.eval_blend_default_tests --condition "$COND" --model-size "$MODEL" --raw-prompt
else
    MODEL=${MODELS[$(( T - 4 ))]}; COND=${CONDS[$(( T - 4 ))]}
    OUT="outputs/behavioral/blend_${COND}_${MODEL}_nfs_nocountry_raw.json"
    if [[ -f "$OUT" ]]; then echo "[threeway] $OUT exists - nothing to do"; exit 0; fi
    echo "[threeway] no country condition=$COND model=$MODEL"
    python evaluate/eval_blend.py --condition "$COND" --model-size "$MODEL" \
        --precision matched_bf16 --neutral-fewshot --no-country --raw-prompt
fi
