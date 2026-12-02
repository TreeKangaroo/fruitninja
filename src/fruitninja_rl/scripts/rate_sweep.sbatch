#!/bin/bash
# Slurm job for MIT ORCD Engaging: throw-rate sweep of one policy on one GPU.
# Scores the checkpoint on the held-out test set at several throw rates
# (fruit/s) and volley sizes (scripts/eval_test_set.py --rates), then plots
# slice rate vs. throw rate (scripts/plot_rate_sweep.py).
#
# Run everything from the repo root, on a login node (orcd-login.mit.edu):
#   uv sync --frozen --python 3.12    # once
#   mkdir -p logs/slurm               # Slurm needs this before the job starts
#   sbatch src/fruitninja_rl/scripts/rate_sweep.sbatch \
#       --checkpoint-file logs/rsl_rl/iiwa_slice/model_2999_xyz.pt
#   squeue --me                                            # PD = waiting, R = running
#   tail -f logs/slurm/fruitninja-rate-sweep_<jobid>.out   # one line per suite
#
# Results: logs/rate_sweep/<checkpoint name>_<jobid>.json and .png
#
# Arguments after the script go to eval_test_set.py and override the defaults
# below (the last value of a flag wins):
#   sbatch src/fruitninja_rl/scripts/rate_sweep.sbatch --checkpoint-file <model.pt> \
#       --rates 5 6 7 8 9 --volleys 1                  # zoom in on the drop
#   sbatch --time=00:20:00 src/fruitninja_rl/scripts/rate_sweep.sbatch \
#       --checkpoint-file <model.pt> --limit 10 --rates 1 4 --volleys 1   # quick test
#   sbatch src/fruitninja_rl/scripts/rate_sweep.sbatch --agent chase   # scripted baseline
#
# Several checkpoints on one plot, afterwards:
#   uv run --no-sync python -m fruitninja_rl.scripts.plot_rate_sweep \
#       logs/rate_sweep/a_<jobid>.json logs/rate_sweep/b_<jobid>.json --labels A B \
#       --out logs/rate_sweep/compare.png

#SBATCH --job-name=fruitninja-rate-sweep
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x_%j.out

set -euo pipefail

die() {
  echo "ERROR: $*" >&2
  exit 1
}

[[ -n "${SLURM_JOB_ID:-}" ]] || die "not in a Slurm job. Start this with sbatch, not on the login node."
cd "${SLURM_SUBMIT_DIR}"
[[ -f pyproject.toml ]] || die "submit from the repo root (submitted from ${PWD})."

# Batch jobs don't load your shell profile, so add uv's default install dirs.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
command -v uv >/dev/null || die "uv not found. Install it: curl -LsSf https://astral.sh/uv/install.sh | sh"
[[ -x .venv/bin/python ]] || die "no .venv. On the login node run: uv sync --frozen --python 3.12"

# Install on the login node, never from inside the job.
export UV_NO_SYNC=1
export PYTHONUNBUFFERED=1
# Nothing is rendered. mjlab would otherwise load EGL on Linux, which fails on
# nodes without it.
export MUJOCO_GL="${MUJOCO_GL:-disable}"

# Pick out the arguments this script needs to know about (the last one wins,
# as in argparse).
checkpoint="" agent="" output="" test_set=eval/test_set_v2.json
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    --checkpoint-file) checkpoint="${args[i + 1]:-}" ;;
    --checkpoint-file=*) checkpoint="${args[i]#*=}" ;;
    --agent) agent="${args[i + 1]:-}" ;;
    --agent=*) agent="${args[i]#*=}" ;;
    --output) output="${args[i + 1]:-}" ;;
    --output=*) output="${args[i]#*=}" ;;
    --test-set) test_set="${args[i + 1]:-}" ;;
    --test-set=*) test_set="${args[i]#*=}" ;;
  esac
done
# Without a checkpoint eval_test_set quietly scores the scripted chase baseline
# instead, so ask for one unless a baseline was requested explicitly.
if [[ -z "$checkpoint" && -z "$agent" ]]; then
  die "pass --checkpoint-file <path/to/model.pt> (or --agent chase / zero for a baseline)."
fi
[[ -z "$checkpoint" || -f "$checkpoint" ]] || die "checkpoint not found: $checkpoint"

[[ -f "$test_set" ]] || die "$test_set not found. Make it on the login node (identical, seed 0):
  uv run --no-sync python -m fruitninja_rl.scripts.make_test_set --max-rate 10 --out eval/test_set_v2.json"

if [[ -z "$output" ]]; then
  name="$(basename "${checkpoint:-$agent}" .pt)"
  output="logs/rate_sweep/${name}_${SLURM_JOB_ID}.json"
fi

echo "job ${SLURM_JOB_ID} on $(hostname), commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
# Fail loudly, because eval_test_set would silently fall back to the CPU.
uv run python -c 'import sys, torch; sys.exit(not torch.cuda.is_available())' ||
  die "torch cannot use a GPU. Either none was allocated, or the driver is too old (uv.lock has CUDA 13, which needs driver 580+)."

defaults=(
  --test-set "$test_set"
  --rates 1 2 3 4 5 6 8 10
  --volleys 1 2 3
  --device cuda:0
  --output "$output"
)

# "$@" comes last, so your arguments win over the defaults.
uv run python -m fruitninja_rl.scripts.eval_test_set "${defaults[@]}" "$@"
uv run python -m fruitninja_rl.scripts.plot_rate_sweep "$output" --out "${output%.json}.png"
echo "done: $output and ${output%.json}.png"
