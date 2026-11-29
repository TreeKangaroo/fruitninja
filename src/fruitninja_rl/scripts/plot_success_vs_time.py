"""Plot cumulative slice success vs. time since fruit release, one line per eval.

The input is the JSON that ``profile_eval --output`` writes, one per checkpoint, e.g.
for a training-iterations ablation:

  for n in 10 100 1000 2000 3000; do
    uv run python -m fruitninja_rl.scripts.profile_eval \\
        --checkpoint-file logs/rsl_rl/iiwa_slice/<run>/model_$n.pt \\
        --num-envs 64 --episodes 192 --output logs/ablation/iters_$n.json
  done
  uv run python -m fruitninja_rl.scripts.plot_success_vs_time logs/ablation/iters_*.json

At time t, a line's y value is the share of fruit sliced within t seconds of their
release: #(spawn-to-slice time <= t) / (sliced + missed). Fruit still in the air when
the eval ended are left out, as in ``slice_rate``. So each line flattens at that
checkpoint's slice rate, and a line that rises earlier means faster intercepts.

Lines are labeled by the training iteration in the checkpoint name (``model_<N>.pt``)
and the env transitions that took (N x steps-per-iter x train envs), or by --labels.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

STEP_DT = 0.02  # [s] control step: intercept times are multiples of this


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
  """95% Wilson score interval for k successes out of n."""
  if n == 0:
    return 0.0, 0.0
  p = k / n
  denom = 1 + z * z / n
  center = (p + z * z / (2 * n)) / denom
  half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
  return max(0.0, center - half), min(1.0, center + half)


def times_ok(x: float) -> bool:
  return not math.isnan(x)


def iteration_of(result: dict) -> int | None:
  m = re.search(r"model_(\d+)\.pt$", result.get("checkpoint") or "")
  return int(m.group(1)) if m else None


def fmt_steps(n: float) -> str:
  for unit, scale in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
    if n >= scale:
      return f"{n / scale:.3g}{unit}"
  return f"{n:.0f}"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("files", nargs="+", type=Path, help="profile_eval --output JSONs")
  parser.add_argument("--labels", nargs="+", default=None,
                      help="one legend label per file (default: from the checkpoint name)")
  parser.add_argument("--out", type=Path, default=Path("logs/ablation/success_vs_time.png"))
  parser.add_argument("--steps-per-iter", type=int, default=24, help="rl_cfg num_steps_per_env")
  parser.add_argument("--num-envs-train", type=int, default=4096, help="envs used in training")
  parser.add_argument("--t-max", type=float, default=None, help="x-axis limit [s]")
  parser.add_argument("--title", default="Slice success vs. time since release")
  args = parser.parse_args()
  if args.labels is not None and len(args.labels) != len(args.files):
    parser.error("--labels needs one label per file")

  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.ticker import MultipleLocator

  runs = []
  for i, path in enumerate(args.files):
    result = json.loads(path.read_text())
    if "raw" not in result:
      raise SystemExit(f"{path}: no raw samples (it was not written by profile_eval --output)")
    it = iteration_of(result)
    if args.labels is not None:
      label = args.labels[i]
    elif it is not None:
      label = f"{it} it ({fmt_steps(it * args.steps_per_iter * args.num_envs_train)} steps)"
    else:
      label = result.get("agent") or path.stem
    runs.append((it, label, result))
  # Sort by iteration (unlabeled agents such as zero/chase go last, in file order).
  runs.sort(key=lambda r: (r[0] is None, r[0] or 0))

  times_all = [t for _, _, r in runs for t in r["raw"]["intercept_time_s"]]
  t_max = args.t_max or max(0.8, (max(times_all) if times_all else 0) + STEP_DT)
  grid = [i * STEP_DT for i in range(int(round(t_max / STEP_DT)) + 1)]

  fig, ax = plt.subplots(figsize=(7, 4.5))
  cmap = plt.get_cmap("viridis")
  rows = []
  for j, (it, label, r) in enumerate(runs):
    times = sorted(r["raw"]["intercept_time_s"])
    f = r["fruits"]
    total = f["sliced"] + f["missed"]
    k = 0
    ys = []
    for t in grid:
      # Small tolerance: times are float multiples of STEP_DT.
      while k < len(times) and times[k] <= t + 1e-9:
        k += 1
      ys.append(100.0 * k / total if total else 0.0)
    color = cmap(0.9 * j / max(1, len(runs) - 1))
    ax.step(grid, ys, where="post", color=color, lw=2, label=label)
    lo, hi = wilson(f["sliced"], total)
    med = statistics.median(times) if times else float("nan")
    rows.append((label, f["sliced"], total, f["sliced"] / total if total else 0.0, lo, hi, med))

  ax.set_xlim(0, t_max)
  ax.set_ylim(0, 100)
  ax.yaxis.set_major_locator(MultipleLocator(10))
  ax.grid(True, alpha=0.3)
  ax.set_xlabel("Time since fruit release [s]")
  ax.set_ylabel("Fruit sliced [%]")
  ax.set_title(args.title)
  ax.legend(title="Training", loc="upper left", fontsize=9)
  fig.tight_layout()
  args.out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(args.out, dpi=200)

  w = max(len(r[0]) for r in rows)
  print(f"{'run':<{w}}  {'sliced/total':>13}  {'slice rate [95% CI]':>22}  {'median t':>9}")
  for label, k, n, p, lo, hi, med in rows:
    print(f"{label:<{w}}  {f'{k}/{n}':>13}  {f'{p:6.1%} [{lo:.1%}, {hi:.1%}]':>22}  "
          + (f"{med:8.3f}s" if times_ok(med) else f"{'-':>9}"))
  print(f"[INFO] wrote {args.out}")


if __name__ == "__main__":
  main()
