"""Iterations to reach a slice rate, per reward-ablation variant.

Reads the training log that ``ablation --collect`` writes (logs/reward_ablation.csv:
variant, seed, iteration, env_steps, Episode_Metrics/slice_rate) and reports, for
each variant, the first iteration at which the 50-iteration rolling mean of the
slice rate reaches each threshold, as mean +/- std over seeds.

  uv run python -m fruitninja_rl.scripts.reward_convergence
  uv run python -m fruitninja_rl.scripts.reward_convergence --per-seed
  # Same settings as logs/reward_ablation_ieee.tex, to check against it:
  uv run python -m fruitninja_rl.scripts.reward_convergence \\
      --thresholds 0.5 0.8 0.9 --ddof 0 --variants full sparse sparse_reg

Definitions:
  * rolling mean at iteration i = mean of the slice rates at iterations i-49..i
    (only defined once a full window of 50 is available);
  * crossing = first iteration whose rolling mean is >= the threshold;
    "never" if the run ends first;
  * mean/std are over the seeds that crossed; --ddof 1 (default) is the sample
    std, --ddof 0 the population std;
  * "faster than full" compares each seed with the same seed of ``full``.

Self-check: every rolling mean is computed twice (a direct mean of the window,
and a running sum), and the script stops if the two disagree.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

METRIC = "Episode_Metrics/slice_rate"


def load(path: Path) -> dict[tuple[str, int], list[tuple[int, float]]]:
  curves: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)
  with path.open() as f:
    for row in csv.DictReader(f):
      curves[(row["variant"], int(row["seed"]))].append(
        (int(row["iteration"]), float(row[METRIC]))
      )
  for key, pts in curves.items():
    pts.sort()
    its = [i for i, _ in pts]
    if len(set(its)) != len(its):
      raise SystemExit(f"{key}: duplicate iterations in the log")
  return dict(curves)


def rolling_direct(y: list[float], window: int) -> list[float | None]:
  return [
    None if i < window - 1 else sum(y[i - window + 1 : i + 1]) / window
    for i in range(len(y))
  ]


def rolling_running_sum(y: list[float], window: int) -> list[float | None]:
  out: list[float | None] = []
  s = 0.0
  for i, v in enumerate(y):
    s += v
    if i >= window:
      s -= y[i - window]
    out.append(s / window if i >= window - 1 else None)
  return out


def crossings(
  pts: list[tuple[int, float]], thresholds: list[float], window: int
) -> list[int | None]:
  its = [i for i, _ in pts]
  y = [v for _, v in pts]
  a = rolling_direct(y, window)
  b = rolling_running_sum(y, window)
  for i, (x1, x2) in enumerate(zip(a, b)):
    if (x1 is None) != (x2 is None) or (x1 is not None and abs(x1 - x2) > 1e-9):
      raise SystemExit(f"rolling-mean self-check failed at index {i}: {x1} vs {x2}")
  return [next((its[i] for i, r in enumerate(a) if r is not None and r >= t), None)
          for t in thresholds]


def mean_std(xs: list[int], ddof: int) -> tuple[float, float]:
  m = sum(xs) / len(xs)
  if len(xs) - ddof <= 0:
    return m, float("nan")
  return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("csv", nargs="?", type=Path, default=Path("logs/reward_ablation.csv"))
  parser.add_argument("--thresholds", nargs="+", type=float, default=[0.90, 0.95, 0.97])
  parser.add_argument("--window", type=int, default=50)
  parser.add_argument("--ddof", type=int, default=1, choices=(0, 1),
                      help="1 = sample std (default), 0 = population std")
  parser.add_argument("--variants", nargs="+", default=None, help="only these, in this order")
  parser.add_argument("--baseline", default="full")
  parser.add_argument("--per-seed", action="store_true", help="also print every seed's crossing")
  args = parser.parse_args()

  curves = load(args.csv)
  variants = args.variants or list(dict.fromkeys(v for v, _ in curves))
  seeds = sorted({s for _, s in curves})
  res = {
    (v, s): crossings(curves[(v, s)], args.thresholds, args.window)
    for v in variants for s in seeds if (v, s) in curves
  }

  def last_key(v: str) -> float:
    xs = [res[(v, s)][-1] for s in seeds if (v, s) in res]
    return math.inf if None in xs else sum(xs) / len(xs)

  if args.variants is None:
    variants.sort(key=last_key)

  heads = [f"to {t:.0%}" for t in args.thresholds]
  last = f"faster than {args.baseline} at {args.thresholds[-1]:.0%}"
  print(f"{'variant':<20}" + "".join(f"{h:>18}" for h in heads) + f"  {last}")
  for v in variants:
    cells = []
    for k in range(len(args.thresholds)):
      xs = [res[(v, s)][k] for s in seeds if (v, s) in res]
      hit = [x for x in xs if x is not None]
      if not hit:
        cells.append("never")
      elif len(hit) < len(xs):
        cells.append(f"{len(hit)}/{len(xs)} seeds")
      else:
        m, sd = mean_std(hit, args.ddof)
        cells.append(f"{m:.0f} ± {sd:.0f}")
    if v == args.baseline:
      cmp = "-"
    else:
      wins = n = 0
      for s in seeds:
        if (v, s) in res and (args.baseline, s) in res:
          mine, base = res[(v, s)][-1], res[(args.baseline, s)][-1]
          n += 1
          wins += mine is not None and (base is None or mine < base)
      cmp = f"{wins} of {n} seeds"
    print(f"{v:<20}" + "".join(f"{c:>18}" for c in cells) + f"  {cmp}")

  if args.per_seed:
    print("\nper seed (first iteration at which the rolling mean reaches the threshold):")
    for v in variants:
      for s in seeds:
        if (v, s) in res:
          vals = "  ".join(f"{h}={x if x is not None else 'never'}"
                           for h, x in zip(heads, res[(v, s)]))
          print(f"  {v:<20} seed {s}  {vals}")
  std = "sample" if args.ddof == 1 else "population"
  print(f"\n[{args.window}-iteration rolling mean; mean ± {std} std over seeds; "
        f"rolling-mean self-check passed]")


if __name__ == "__main__":
  main()
