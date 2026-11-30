"""Generate the held-out test set for the domain-randomization ablation.

  uv run python -m fruitninja_rl.scripts.make_test_set            # eval/test_set_v1.json
  uv run python -m fruitninja_rl.scripts.make_test_set --n 200 --seed 0 --out eval/test_set_v1.json

The test set is a fixed list of ``--n`` environment settings, drawn once from a
fixed seed and then committed. Every policy is scored on exactly this list
(scripts/eval_test_set.py), so a policy trained without randomization does not
get an easier, in-distribution test than one trained with it.

Each setting has:
  * ``params``: one value of every factor in ``mdp.domain_rand.FACTORS``, drawn
    uniformly from the same range training uses when that factor's group is on;
  * ``throws``: a full stream of fruit, each with the gap since the previous
    throw (before ``gap_scale``; 0 for the first), its trajectory kind, and its
    start state (x, y, z, vx, vy, vz) drawn like ``FruitPool.spawn`` does.
    There are enough throws for a full episode at the smallest gap_scale;
    eval_test_set turns gaps into throw steps for the suite's gap_scale and
    drops what falls after the episode.

The file is plain JSON so it can be diffed and read by the trajectory
optimization side too.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fruitninja_common.fruit import SPAWN_INTERVAL_S, TRAJECTORIES
from fruitninja_rl.tasks.mdp.domain_rand import FACTORS

VERSION = 1
STEP_DT = 0.02  # [s] policy step (decimation 4 x 5 ms)
EPISODE_LENGTH_S = 10.0  # slicing_env_cfg.EPISODE_LENGTH_S (multi-fruit)


def sample_params(rng: np.random.Generator) -> dict[str, float]:
  out = {}
  for name, f in FACTORS.items():
    if f.integer:
      out[name] = int(rng.integers(int(f.lo), int(f.hi) + 1))
    else:
      out[name] = float(rng.uniform(f.lo, f.hi))
  return out


def sample_throws(rng: np.random.Generator) -> list[list]:
  kinds = list(TRAJECTORIES)
  weights = np.array([TRAJECTORIES[k].weight for k in kinds], dtype=float)
  weights /= weights.sum()
  min_scale = FACTORS["gap_scale"].lo
  lo, hi = SPAWN_INTERVAL_S
  throws, t = [], 0.0
  # Cover the episode even when every gap is shrunk by the smallest gap_scale.
  while t * min_scale <= EPISODE_LENGTH_S:
    gap = 0.0 if not throws else float(rng.uniform(lo, hi))
    t += gap
    kind = kinds[rng.choice(len(kinds), p=weights)]
    r = TRAJECTORIES[kind]
    start = [float(rng.uniform(a, b)) for a, b in (r.x, r.y, r.z, r.vx, r.vy, r.vz)]
    throws.append([round(gap, 6), kind, *(round(v, 6) for v in start)])
  return throws


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--n", type=int, default=200, help="number of settings")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", type=Path, default=Path("eval/test_set_v1.json"))
  parser.add_argument("--force", action="store_true", help="overwrite an existing file")
  args = parser.parse_args()
  if args.out.exists() and not args.force:
    raise SystemExit(f"{args.out} exists; the test set must stay fixed (use --force to replace)")

  rng = np.random.default_rng(args.seed)
  settings = [
    {"id": i, "params": sample_params(rng), "throws": sample_throws(rng)} for i in range(args.n)
  ]
  data = {
    "version": VERSION,
    "seed": args.seed,
    "n": args.n,
    "step_dt": STEP_DT,
    "episode_length_s": EPISODE_LENGTH_S,
    "spawn_interval_s": list(SPAWN_INTERVAL_S),
    "factors": {
      name: {"group": f.group, "nominal": f.nominal, "lo": f.lo, "hi": f.hi, "doc": f.doc}
      for name, f in FACTORS.items()
    },
    "throw_fields": ["gap_s", "kind", "x", "y", "z", "vx", "vy", "vz"],
    "settings": settings,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(data, indent=1))
  n_throws = sum(len(s["throws"]) for s in settings)
  print(f"[INFO] wrote {args.out}: {args.n} settings, {n_throws} throws (seed {args.seed})")


if __name__ == "__main__":
  main()
