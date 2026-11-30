#!/bin/bash
# Score every finished domain-randomization ablation run on the fixed test set
# (eval/test_set_v1.json), then print the table. One GPU; runs already scored
# are skipped, so it is safe to resubmit while training jobs are still finishing.
#
#   mkdir -p logs/slurm
#   sbatch src/fruitninja_rl/scripts/dr_eval.sbatch
#   tail -f logs/slurm/fruitninja-dr-eval_<jobid>.out
# Results: logs/dr_ablation/eval/*.json, logs/dr_ablation/dr_ablation.{csv,tex}.

#SBATCH --job-name=fruitninja-dr-eval
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export UV_NO_SYNC=1
export PYTHONUNBUFFERED=1
exec uv run python -m fruitninja_rl.scripts.dr_ablation --eval-all "$@"
