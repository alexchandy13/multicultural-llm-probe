#!/bin/bash
#SBATCH --job-name=country_probe_qwen35
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --requeue
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/country_probe_all_qwen35_instruct_scav.%j.out
#SBATCH --error=slurm/country_probe_all_qwen35_instruct_scav.%j.err

# The full country-probe set for Qwen3.5-9B (post-trained, qwen35_instruct),
# matching what was run for Llama-3.1-8B-Instruct:
#   1. extract named + nocountry hidden states (23,032 BLEnD questions each)
#   2. country-identity probe on named prompts, stratified by behavior
#   3. assumed-country probe (named-trained probe on nocountry states)
#   4. MMLU math/science control
# Behavioral files for Qwen use the "offshelf" condition slug.
#
# Hidden-state caches (~6 GB each) are symlinked to scratch under
# outputs/probing/hidden_states/qwen35_instruct_{named,nocountry}_country_identity;
# create them before submitting. Extraction and steps 3-4 resume if rerun.
#
# Scavenger copy (preemptible; requeues and resumes). Never let it run
# alongside the clip job: both write the same hidden-state caches. If both
# are queued, cancel the other as soon as one starts running.
#
# Submit with: sbatch slurm/country_probe_all_qwen35_instruct_scav_job.sh

set -euo pipefail
source env.sh
source /fs/nexus-scratch/$USER/miniforge/etc/profile.d/conda.sh
conda activate llm
M=qwen35_instruct

echo "[qwen35] checking that batch padding does not change hidden states"
python - <<'PY'
import numpy as np
from evaluate._common import load_model_for_eval, resolve_condition
from probing.extract import hidden_states_for_batch
tok, model = load_model_for_eval(resolve_condition("base", model_size="qwen35_instruct"), precision="matched_bf16")
tok.padding_side = "right"
short = "What is a common snack in Spain? Answer:"
long = "Which city is the primary commercial hub in Algeria? Choose one option from the list given below.\n\nA. x\nB. y\n\nAnswer:"
alone = hidden_states_for_batch(model, tok, [short])
batched = hidden_states_for_batch(model, tok, [short, long])
rel = max(np.linalg.norm(a[0].astype(np.float32) - b[0].astype(np.float32)) / (np.linalg.norm(a[0].astype(np.float32)) + 1e-6)
          for a, b in zip(alone, batched))
print(f"{len(alone)} hidden states x {alone[0].shape[-1]}d; max relative diff alone vs padded batch = {rel:.2e}")
assert rel < 0.05, "right-padded batches change the last-token state for this model"
PY

for cond in named nocountry; do
    echo "[qwen35] extracting $cond"
    python -m probing.extract_country_probe --model-size $M --prompt-condition $cond
done

echo "[qwen35] country-identity probe (named)"
python -m probing.train_country_probe --model-size $M --behavior-condition offshelf

echo "[qwen35] assumed-country probe"
python -m probing.assumed_country_probe --model-size $M --behavior-condition offshelf

echo "[qwen35] MMLU control"
python -m probing.assumed_country_control --model-size $M
