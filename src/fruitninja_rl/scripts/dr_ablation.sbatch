#!/bin/bash
# Slurm job array for the domain-randomization ablation (scripts/dr_ablation.py):
# one training run per (variant, seed), one GPU each. Each task runs
# train.sbatch, so it gets the same GPU/EGL/wandb checks as a single training job.
#
# From the repo root, on a login node:
#   uv run python -m fruitninja_rl.scripts.dr_ablation --list   # count the jobs
#   mkdir -p logs/slurm
#   sbatch src/fruitninja_rl/scripts/dr_ablation.sbatch
#   sbatch --array=3-5 src/fruitninja_rl/scripts/dr_ablation.sbatch   # a subset
#   sbatch src/fruitninja_rl/scripts/dr_eval.sbatch                   # when done
#
# Set --array to 0-(N-1) for the N jobs that --list reports; "%8" caps how many
# run at once.

#SBATCH --job-name=fruitninja-dr-ablation
#SBATCH --array=0-20%8
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# Train args for this task; they come after train.sbatch's defaults, so they win.
read -r -a args <<<"$(uv run --no-sync python -m fruitninja_rl.scripts.dr_ablation --args "${SLURM_ARRAY_TASK_ID}")"
echo "[dr_ablation] task ${SLURM_ARRAY_TASK_ID}: ${args[*]}"
exec bash src/fruitninja_rl/scripts/train.sbatch "${args[@]}"
