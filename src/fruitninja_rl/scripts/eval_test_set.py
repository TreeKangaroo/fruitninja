"""Score a policy on the fixed held-out test set (scripts/make_test_set.py).

  uv run python -m fruitninja_rl.scripts.eval_test_set \\
      --checkpoint-file logs/rsl_rl/iiwa_slice/<run>/model_3000.pt \\
      --output logs/dr_ablation/eval/<run>.json
  uv run python -m fruitninja_rl.scripts.eval_test_set --agent chase --suites nominal act_lag_4

One env per test-set setting, one full episode each. Fruit replay the
setting's throw list (FruitPool replay mode) and the randomized parameters are
pinned (DomainRand fixed mode), so every policy sees exactly the same fruit
under exactly the same conditions. The policy is deterministic (action mean)
and the remaining randomness (initial joint offsets, jitter draws) is seeded and
does not depend on the policy, so the score of a checkpoint is reproducible.

Suites reuse the same settings and throws with different parameters:
  nominal          every factor at its nominal value (the unrandomized task)
  full             every factor at the setting's sampled value
  only_<group>     that group's factors sampled, the rest nominal
                   (groups: latency, dynamics, fruit_size, timing, blade_speed)
  obs_lag_<k>      fruit observation k policy steps late (20 ms each), rest nominal
  act_lag_<k>      commands take effect k policy steps late, rest nominal

The headline number is slice rate = sliced / (sliced + missed); fruit still in
the air when the episode ends are not counted.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from fruitninja_rl.scripts.plot_success_vs_time import wilson
from fruitninja_rl.scripts.profile_eval import make_policy
from fruitninja_rl.tasks import MULTI_FRUIT_TASK
from fruitninja_rl.tasks.mdp import FACTORS, GROUPS, get_domain_rand, get_fruit_pool
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

LAGS = (1, 2, 4)
DEFAULT_SUITES = (
  "nominal",
  "full",
  *(f"only_{g}" for g in GROUPS),
  *(f"obs_lag_{k}" for k in LAGS),
  *(f"act_lag_{k}" for k in LAGS),
)


def suite_params(suite: str, settings: list[dict]) -> dict[str, list[float]]:
  """Factor name -> one value per setting, for the factors this suite changes."""
  if suite == "nominal":
    return {}
  if suite == "full":
    return {name: [s["params"][name] for s in settings] for name in FACTORS}
  if suite.startswith("only_"):
    group = suite[len("only_"):]
    if group not in GROUPS:
      raise ValueError(f"unknown group in suite {suite!r}; groups: {GROUPS}")
    return {
      name: [s["params"][name] for s in settings]
      for name, f in FACTORS.items()
      if f.group == group
    }
  for factor, prefix in (("obs_lag", "obs_lag_"), ("act_lag", "act_lag_")):
    if suite.startswith(prefix):
      return {factor: [int(suite[len(prefix):])] * len(settings)}
  raise ValueError(f"unknown suite {suite!r}")


def throw_schedule(
  settings: list[dict], gap_scale: list[float], step_dt: float, episode_steps: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """(steps (n, S), starts (n, S, 6), counts (n,)) for FruitPool.set_schedule.

  Gaps become whole steps the same way FruitPool does it live:
  max(1, round(gap * gap_scale / step_dt)). The first throw is at step 0."""
  rows = []
  for s, scale in zip(settings, gap_scale, strict=True):
    step, row = 0, []
    for j, (gap, _kind, *start) in enumerate(s["throws"]):
      if j > 0:
        step += max(1, round(gap * scale / step_dt))
      if step >= episode_steps:
        break
      row.append((step, start))
    rows.append(row)
  width = max(len(r) for r in rows)
  steps = torch.full((len(rows), width), 1 << 30, dtype=torch.long)
  starts = torch.zeros(len(rows), width, 6)
  for i, row in enumerate(rows):
    for j, (step, start) in enumerate(row):
      steps[i, j] = step
      starts[i, j] = torch.tensor(start)
  counts = torch.tensor([len(r) for r in rows])
  return steps, starts, counts


def run_suite(env: RslRlVecEnvWrapper, policy, settings, suite: str, seed: int) -> dict:
  raw: ManagerBasedRlEnv = env.unwrapped
  dr = get_domain_rand(raw)
  pool = get_fruit_pool(raw)
  params = suite_params(suite, settings)
  dr.set_fixed(raw, {k: torch.tensor(v) for k, v in params.items()})
  gap_scale = params.get("gap_scale", [FACTORS["gap_scale"].nominal] * len(settings))
  pool.set_schedule(*throw_schedule(settings, gap_scale, raw.step_dt, raw.max_episode_length))

  ManagerBasedRlEnv.seed(seed)
  obs, _ = env.reset()
  sliced = torch.zeros(raw.num_envs, device=raw.device)
  missed = torch.zeros(raw.num_envs, device=raw.device)
  # One episode: the timeout on the last step resets every env, after this
  # step's slices and misses were counted (rewards run before the reset).
  last = raw.max_episode_length - 1
  for i in range(raw.max_episode_length):
    if i == last:
      spawned = pool.spawned_count.clone()  # the reset below wipes it
    with torch.inference_mode():
      action = policy(obs)
    obs, *_ = env.step(action)
    sliced += pool.new_slices
    missed += pool.new_misses
  k, n = int(sliced.sum()), int((sliced + missed).sum())
  lo, hi = wilson(k, n)
  return {
    "sliced": k,
    "missed": int(missed.sum()),
    "spawned": int(spawned.sum()),
    "slice_rate": k / n if n else 0.0,
    "ci95": [lo, hi],
    "per_setting": {"sliced": sliced.long().tolist(), "missed": missed.long().tolist()},
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--checkpoint-file", default=None)
  parser.add_argument("--agent", choices=["trained", "chase", "zero"], default=None,
                      help="default: trained if --checkpoint-file is given, else chase")
  parser.add_argument("--test-set", type=Path, default=Path("eval/test_set_v1.json"))
  parser.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES))
  parser.add_argument("--limit", type=int, default=None,
                      help="use only the first N settings (quick checks)")
  parser.add_argument("--seed", type=int, default=0, help="eval seed (keep fixed)")
  parser.add_argument("--device", default=None)
  parser.add_argument("--output", type=Path, default=None, help="write results as JSON")
  args = parser.parse_args()
  if args.agent is None:
    args.agent = "trained" if args.checkpoint_file else "chase"
  for suite in args.suites:
    suite_params(suite, [])  # fail early on a typo

  test = json.loads(args.test_set.read_text())
  settings = test["settings"][: args.limit]
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(MULTI_FRUIT_TASK, play=True)
  env_cfg.scene.num_envs = len(settings)
  env_cfg.seed = args.seed
  agent_cfg = load_rl_cfg(MULTI_FRUIT_TASK)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(env_cfg, device=device),
                           clip_actions=agent_cfg.clip_actions)
  raw = env.unwrapped
  if not math.isclose(raw.step_dt, test["step_dt"]) or not math.isclose(
    raw.max_episode_length_s, test["episode_length_s"]
  ):
    raise SystemExit(f"test set was made for step_dt {test['step_dt']} s and "
                     f"{test['episode_length_s']} s episodes; env has {raw.step_dt} s, "
                     f"{raw.max_episode_length_s} s")
  policy = make_policy(args, env, MULTI_FRUIT_TASK, device)
  print(f"[INFO] {args.agent} on {args.test_set} ({len(settings)} settings, {device})")

  results = {}
  for suite in args.suites:
    t0 = time.perf_counter()
    r = run_suite(env, policy, settings, suite, args.seed)
    results[suite] = r
    lo, hi = r["ci95"]
    print(f"  {suite:<20} slice rate {r['slice_rate']:6.1%}  [{lo:.1%}, {hi:.1%}]  "
          f"{r['sliced']:>5}/{r['sliced'] + r['missed']:<5} ({time.perf_counter() - t0:.0f} s)",
          flush=True)

  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
      "agent": args.agent,
      "checkpoint": args.checkpoint_file,
      "test_set": str(args.test_set),
      "test_set_seed": test["seed"],
      "num_settings": len(settings),
      "eval_seed": args.seed,
      "suites": results,
    }, indent=1))
    print(f"[INFO] wrote {args.output}")
  env.close()


if __name__ == "__main__":
  main()
