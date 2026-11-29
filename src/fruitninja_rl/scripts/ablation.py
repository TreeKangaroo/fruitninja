"""Reward ablation: leave one reward term out at a time, plus sparse 0/1 baselines.

Every variant uses the same algorithm, hyperparameters, randomization,
observations, training budget (COMMON_ARGS) and seeds (SEEDS); only the reward
changes. Runs are compared on the task metric (METRIC, the fraction of fruit
sliced), never on return, because the reward scales differ.

Job index i -> variant i // len(SEEDS), seed i % len(SEEDS):

  uv run python -m fruitninja_rl.scripts.ablation --list             # all jobs
  uv run python -m fruitninja_rl.scripts.ablation --index 39 --dry-run
  uv run python -m fruitninja_rl.scripts.ablation --index 39         # train job 39
  uv run python -m fruitninja_rl.scripts.ablation --args 39          # train args only
  sbatch src/fruitninja_rl/scripts/ablation.sbatch                   # all, on Slurm
  uv run python -m fruitninja_rl.scripts.ablation --collect          # curves + table

Anything after ``--`` is passed through to train (e.g. for a short test run).

Variants keep the full reward's weights (slice +10, miss -5) and remove one
term. ``sparse`` / ``sparse_reg`` use the 0/1 convention (+1 per slice). rsl_rl
normalizes advantages over the batch, so scaling every term by one constant
does not change the policy update: "slice only at +10" is the same as 0/1.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

R = "--env.rewards"
SPARSE = [
  f"{R}.slice.weight", "50",  # x step_dt 0.02 = +1 per slice
  f"{R}.fruit-missed.weight", "0",
  f"{R}.staged-slice-reward.weight", "0",
]
NO_REGULARIZERS = [
  f"{R}.action-rate-l2.weight", "0",
  f"{R}.joint-pos-limits.weight", "0",
  f"{R}.joint-vel-limits.weight", "0",
]
STAGED = f"{R}.staged-slice-reward.params"

VARIANTS: dict[str, list[str]] = {
  "full": [],  # policy A: the full shaped reward
  "no_miss_penalty": [f"{R}.fruit-missed.weight", "0"],
  "no_shaping": [f"{R}.staged-slice-reward.weight", "0"],
  # staged = reaching * (1 + slicing): keep only one of the two parts.
  "reach_only": [f"{R}.staged-slice-reward.weight", "0", f"{R}.ee-fruit-proximity.weight", "1.0"],
  "no_reach_gate": [f"{R}.staged-slice-reward.weight", "0", f"{R}.slice-object-reward.weight", "1.0"],
  # The factors inside the slicing part.
  "no_alignment": [f"{STAGED}.use-alignment", "False"],
  "no_intercept": [f"{STAGED}.use-intercept", "False"],
  "no_speed": [f"{STAGED}.use-speed", "False"],
  "no_cut_bonus": [f"{STAGED}.use-cut-bonus", "False"],
  # Motion regularizers.
  "no_action_rate": [f"{R}.action-rate-l2.weight", "0"],
  "no_joint_pos_limits": [f"{R}.joint-pos-limits.weight", "0"],
  "no_joint_vel_limits": [f"{R}.joint-vel-limits.weight", "0"],
  # Policy B: +1 per slice, regularizers kept (B+reg) or removed (strict 0/1).
  "sparse_reg": SPARSE,
  "sparse": SPARSE + NO_REGULARIZERS,
}
SEEDS = [0, 1, 2]
NUM_ENVS = 4096
STEPS_PER_ENV = 24  # rl_cfg.py num_steps_per_env
COMMON_ARGS = [
  "--env.scene.num-envs", str(NUM_ENVS),
  "--agent.max-iterations", "3000",
  "--video", "False",
]
LOG_ROOT = Path("logs/rsl_rl")
EXPERIMENT = "iiwa_slice"  # rl_cfg.py experiment_name
METRIC = "Episode_Metrics/slice_rate"
OUT_DIR = Path("logs/ablation")
# Panel (a) of the plot; every other variant goes in panel (b) with "full".
HEADLINE = ("full", "sparse_reg", "sparse")


def jobs() -> list[tuple[str, int]]:
  return [(v, s) for v in VARIANTS for s in SEEDS]


def run_name(variant: str, seed: int) -> str:
  return f"abl_{variant}_s{seed}"


def train_args(index: int) -> list[str]:
  variant, seed = jobs()[index]
  return [
    *COMMON_ARGS,
    *VARIANTS[variant],
    "--agent.run-name", run_name(variant, seed),
    "--agent.seed", str(seed),
    "--env.seed", str(seed),
  ]


# ---------------------------------------------------------------- analysis


def read_curve(run_dir: Path) -> list[tuple[int, float]] | None:
  """(iteration, METRIC) pairs from a run's tensorboard event files."""
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

  acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
  acc.Reload()
  if METRIC not in acc.Tags().get("scalars", []):
    return None
  return [(e.step, e.value) for e in acc.Scalars(METRIC)]


def _tail_mean(values: list[float], frac: float = 0.1) -> float:
  tail = values[-max(1, int(len(values) * frac)) :]
  return sum(tail) / len(tail)


def collect(log_root: Path, out_dir: Path) -> None:
  import numpy as np

  exp_dir = log_root / EXPERIMENT
  curves: dict[str, dict[int, list[tuple[int, float]]]] = {v: {} for v in VARIANTS}
  for variant, seed in jobs():
    # Run dirs are "<date>_<run_name>"; take the newest if it was rerun.
    dirs = sorted(exp_dir.glob(f"*_{run_name(variant, seed)}"))
    curve = read_curve(dirs[-1]) if dirs else None
    if curve:
      curves[variant][seed] = curve

  out_dir.mkdir(parents=True, exist_ok=True)
  csv_path = out_dir / "reward_ablation.csv"
  with csv_path.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant", "seed", "iteration", "env_steps", METRIC])
    for variant, by_seed in curves.items():
      for seed, curve in by_seed.items():
        for it, val in curve:
          w.writerow([variant, seed, it, it * NUM_ENVS * STEPS_PER_ENV, val])

  # Mean/std over seeds, on the iterations all seeds of a variant have logged.
  stats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
  finals: dict[str, list[float]] = {}
  for variant, by_seed in curves.items():
    if not by_seed:
      continue
    n = min(len(c) for c in by_seed.values())
    its = np.array([it for it, _ in next(iter(by_seed.values()))[:n]])
    vals = np.array([[v for _, v in c[:n]] for c in by_seed.values()])
    stats[variant] = (its * NUM_ENVS * STEPS_PER_ENV, vals.mean(0), vals.std(0))
    finals[variant] = [_tail_mean([v for _, v in c]) for c in by_seed.values()]

  # Env steps until the seed-mean curve first reaches half of full's final rate.
  target = 0.5 * float(np.mean(finals["full"])) if "full" in finals else None
  if target is not None and target <= 0:
    target = None  # full has not learned yet; the threshold would be meaningless

  def steps_to_target(variant: str) -> str:
    if target is None or variant not in stats:
      return "-"
    steps, mean, _ = stats[variant]
    hit = np.nonzero(mean >= target)[0]
    return f"{steps[hit[0]] / 1e6:.0f}M" if hit.size else "never"

  print(f"{'variant':<20} {'seeds':>5} {'final slice_rate':>18} {'steps to 50% of full':>21}")
  for variant in VARIANTS:
    f = finals.get(variant)
    final = f"{np.mean(f):.3f} ± {np.std(f):.3f}" if f else "-"
    print(f"{variant:<20} {len(f or []):>5} {final:>18} {steps_to_target(variant):>21}")
  print(f"\n{METRIC}: mean over the last 10% of iterations, mean ± std over seeds.")
  print(f"Wrote {csv_path}")

  if not stats:
    return
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
  panels = (
    ("Shaped (A) vs sparse 0/1 (B)", [v for v in HEADLINE if v in stats]),
    ("Leave one term out", [v for v in VARIANTS if v in stats and v not in HEADLINE[1:]]),
  )
  for ax, (title, names) in zip(axes, panels, strict=True):
    for variant in names:
      steps, mean, std = stats[variant]
      kw = {"color": "black", "lw": 2.0} if variant == "full" else {"lw": 1.2}
      (line,) = ax.plot(steps / 1e6, mean, label=variant, **kw)
      ax.fill_between(steps / 1e6, mean - std, mean + std, color=line.get_color(), alpha=0.15)
    ax.set_title(title)
    ax.set_xlabel("env steps [M]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
  axes[0].set_ylabel("fraction of fruit sliced")
  fig.tight_layout()
  png_path = out_dir / "reward_ablation.png"
  fig.savefig(png_path, dpi=150)
  print(f"Wrote {png_path}")


def main() -> None:
  argv = sys.argv[1:]
  extra = argv[argv.index("--") + 1 :] if "--" in argv else []
  own = argv[: argv.index("--")] if "--" in argv else argv

  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--index", type=int, help="job index (default: $SLURM_ARRAY_TASK_ID)")
  parser.add_argument("--list", action="store_true", help="print the jobs and exit")
  parser.add_argument("--dry-run", action="store_true", help="print the command only")
  parser.add_argument("--args", type=int, metavar="INDEX", help="print train args for a job")
  parser.add_argument("--collect", action="store_true", help="learning curves + final table")
  parser.add_argument("--log-root", type=Path, default=LOG_ROOT, help="for --collect")
  parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="for --collect")
  args = parser.parse_args(own)

  all_jobs = jobs()
  if args.list:
    for i, (variant, seed) in enumerate(all_jobs):
      print(f"{i:>3} {run_name(variant, seed):<28} {' '.join(VARIANTS[variant])}")
    print(f"{len(all_jobs)} jobs -> use a job array of 0-{len(all_jobs) - 1}")
    return
  if args.collect:
    collect(args.log_root, args.out_dir)
    return
  if args.args is not None:
    print(" ".join(train_args(args.args) + extra))
    return

  index = args.index
  if index is None and "SLURM_ARRAY_TASK_ID" in os.environ:
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
  if index is None or not 0 <= index < len(all_jobs):
    parser.error(f"need --index in [0, {len(all_jobs) - 1}] (or SLURM_ARRAY_TASK_ID)")

  cmd = [sys.executable, "-m", "fruitninja_rl.scripts.train", *train_args(index), *extra]
  print("[ablation]", " ".join(cmd), flush=True)
  if not args.dry_run:
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
  main()
