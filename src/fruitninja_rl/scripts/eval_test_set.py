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
  rate_<r>         r fruit per second on average (the setting's gaps scaled by
                   NOMINAL_RATE / r), every factor nominal
  rate_<r>_v<N>    the same rate, thrown in volleys of N fruit at once (one
                   volley every N / r seconds)

Throw-rate sweep (slice rate vs fruit/s; plot with scripts/plot_rate_sweep.py).
It needs a test set that covers the fastest rate (make_test_set --max-rate):
  uv run python -m fruitninja_rl.scripts.eval_test_set \\
      --checkpoint-file <model.pt> --test-set eval/test_set_v2.json \\
      --rates 1 2 3 4 5 6 8 10 --volleys 1 2 3 --output logs/rate_sweep/<run>.json

Rate suites lift the pool's cap on fruit in the air (``--slots``, by default
enough that no throw is skipped); the policy still observes only the
OBS_FRUITS lowest fruit, so trained checkpoints load unchanged. Without rate
suites the pool keeps its training size (NUM_FRUIT_SLOTS), so the other suites
score as before.

The headline number is slice rate = sliced / (sliced + missed); fruit still in
the air when the episode ends are not counted.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

from dataclasses import asdict

from fruitninja_common.fruit import MAX_AIR_TIME_S, NUM_FRUIT_SLOTS
from fruitninja_rl.scripts.make_test_set import NOMINAL_RATE
from fruitninja_rl.scripts.smoke_test import chase_fruit
from fruitninja_rl.tasks import MULTI_FRUIT_TASK
from fruitninja_rl.tasks.mdp import FACTORS, GROUPS, get_domain_rand, get_fruit_pool
from fruitninja_rl.tasks.slicing_env_cfg import make_slicing_env_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

LAGS = (1, 2, 4)
# Throw rates [fruit/s] seen in training: NOMINAL_RATE over the gap_scale range.
TRAINING_RATE_RANGE = (
  NOMINAL_RATE / FACTORS["gap_scale"].hi,
  NOMINAL_RATE / FACTORS["gap_scale"].lo,
)
RATE_SUITE = re.compile(r"rate_(\d+(?:\.\d+)?)(?:_v(\d+))?")


def rate_suite(suite: str) -> tuple[float, int] | None:
  """(fruit/s, volley size) of a ``rate_<r>[_v<N>]`` suite, else None."""
  m = RATE_SUITE.fullmatch(suite)
  if m is None:
    return None
  rate, volley = float(m[1]), int(m[2] or 1)
  if rate <= 0 or volley < 1:
    raise ValueError(f"bad rate suite {suite!r}")
  return rate, volley


def rate_suite_name(rate: float, volley: int) -> str:
  return f"rate_{rate:g}" + (f"_v{volley}" if volley > 1 else "")


def default_slots(suites: list[str]) -> int:
  """Pool size: the training one, unless a rate suite needs more to never skip a
  throw (2x the mean number in the air, plus a volley, for bursts)."""
  rates = [r for r in map(rate_suite, suites) if r is not None]
  if not rates:
    return NUM_FRUIT_SLOTS
  need = max(math.ceil(2 * rate * MAX_AIR_TIME_S) + volley for rate, volley in rates)
  return max(NUM_FRUIT_SLOTS, need)
DEFAULT_SUITES = (
  "nominal",
  "full",
  *(f"only_{g}" for g in GROUPS),
  *(f"obs_lag_{k}" for k in LAGS),
  *(f"act_lag_{k}" for k in LAGS),
)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
  """95% Wilson score interval for k successes out of n."""
  if n == 0:
    return 0.0, 0.0
  p = k / n
  denom = 1 + z * z / n
  center = (p + z * z / (2 * n)) / denom
  half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
  return max(0.0, center - half), min(1.0, center + half)


def make_policy(args, env: RslRlVecEnvWrapper, task_id: str, device: str):
  """Deterministic policy (the actor's mean action), or a scripted baseline."""
  raw: ManagerBasedRlEnv = env.unwrapped
  if args.agent == "zero":
    return lambda obs: torch.zeros(env.num_envs, env.num_actions, device=device)
  if args.agent == "chase":
    return lambda obs: chase_fruit(raw)
  if args.checkpoint_file is None:
    raise SystemExit("--agent trained needs --checkpoint-file")
  agent_cfg = load_rl_cfg(task_id)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(args.checkpoint_file, load_cfg={"actor": True}, strict=True, map_location=device)
  return runner.get_inference_policy(device=device)


def suite_params(suite: str, settings: list[dict]) -> dict[str, list[float]]:
  """Factor name -> one value per setting, for the factors this suite changes."""
  if suite == "nominal" or rate_suite(suite) is not None:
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
  settings: list[dict],
  gap_scale: list[float],
  step_dt: float,
  episode_steps: int,
  volley: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """(steps (n, S), starts (n, S, 6), counts (n,)) for FruitPool.set_schedule.

  Gaps become whole steps the same way FruitPool does it live:
  max(1, round(gap * gap_scale / step_dt)). The first throw is at step 0.

  With ``volley`` N > 1, consecutive throws are grouped N at a time: a group is
  thrown on one step, and the gap to the next group is the sum of the N gaps it
  replaces, so the average rate stays the same. Every fruit keeps its own start
  state."""
  rows, ran_out = [], 0
  for s, scale in zip(settings, gap_scale, strict=True):
    step, row, group_gap = 0, [], 0.0
    throws = s["throws"]
    for j, (gap, _kind, *start) in enumerate(throws):
      if j > 0:
        group_gap += gap
        if j % volley == 0:  # first throw of a new group
          step += max(1, round(group_gap * scale / step_dt))
          group_gap = 0.0
      if step >= episode_steps:
        break
      row.append((step, start))
    else:
      ran_out += 1
    rows.append(row)
  if ran_out:
    print(f"[WARN] {ran_out}/{len(settings)} settings ran out of throws before the episode "
          f"ended; regenerate the test set with a higher make_test_set --max-rate")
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
  rate = rate_suite(suite)
  if rate is not None:
    gap_scale = [NOMINAL_RATE / rate[0]] * len(settings)
    volley = rate[1]
  else:
    gap_scale = params.get("gap_scale", [FACTORS["gap_scale"].nominal] * len(settings))
    volley = 1
  schedule = throw_schedule(settings, gap_scale, raw.step_dt, raw.max_episode_length, volley)
  pool.set_schedule(*schedule)
  # The rate actually scheduled (gaps are rounded to whole steps).
  realized_rate = float(schedule[2].float().mean()) / raw.max_episode_length_s

  ManagerBasedRlEnv.seed(seed)
  obs, _ = env.reset()
  sliced = torch.zeros(raw.num_envs, device=raw.device)
  missed = torch.zeros(raw.num_envs, device=raw.device)
  in_air_sum = torch.zeros(raw.num_envs, device=raw.device)
  peak_in_air = 0
  # One episode: the timeout on the last step resets every env, after this
  # step's slices and misses were counted (rewards run before the reset).
  last = raw.max_episode_length - 1
  for i in range(raw.max_episode_length):
    if i == last:
      # The reset below wipes these.
      spawned = pool.spawned_count.clone()
      skipped = pool.skipped_count.clone()
    with torch.inference_mode():
      action = policy(obs)
    obs, *_ = env.step(action)
    sliced += pool.new_slices
    missed += pool.new_misses
    if i < last:
      in_air = pool.active.sum(1)
      in_air_sum += in_air
      peak_in_air = max(peak_in_air, int(in_air.max()))
  k, n = int(sliced.sum()), int((sliced + missed).sum())
  lo, hi = wilson(k, n)
  out = {
    "sliced": k,
    "missed": int(missed.sum()),
    "spawned": int(spawned.sum()),
    "skipped": int(skipped.sum()),
    "slice_rate": k / n if n else 0.0,
    "ci95": [lo, hi],
    "realized_rate": realized_rate,
    "mean_in_air": float(in_air_sum.mean()) / last,
    "peak_in_air": peak_in_air,
    "per_setting": {"sliced": sliced.long().tolist(), "missed": missed.long().tolist()},
  }
  if rate is not None:
    out["rate"], out["volley"] = rate
  # (The training-sized pool caps the other suites on purpose, as in training.)
  if rate is not None and out["skipped"]:
    print(f"[WARN] {suite}: {out['skipped']} throws skipped, all {len(pool.names)} slots busy "
          f"(peak {peak_in_air} in the air); raise --slots")
  return out


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--checkpoint-file", default=None)
  parser.add_argument("--agent", choices=["trained", "chase", "zero"], default=None,
                      help="default: trained if --checkpoint-file is given, else chase")
  parser.add_argument("--test-set", type=Path, default=Path("eval/test_set_v1.json"))
  parser.add_argument("--suites", nargs="+", default=None,
                      help="default: the domain-randomization suites, or none when "
                           "--rates is given")
  parser.add_argument("--rates", nargs="+", type=float, default=None,
                      help="[fruit/s] add a rate_<r> suite per rate (and per --volleys)")
  parser.add_argument("--volleys", nargs="+", type=int, default=[1],
                      help="volley sizes for --rates (1 = one fruit at a time)")
  parser.add_argument("--slots", type=int, default=None,
                      help="fruit bodies per env (cap on fruit in the air); default: "
                           f"{NUM_FRUIT_SLOTS} as in training, or enough that rate suites "
                           "never skip a throw")
  parser.add_argument("--limit", type=int, default=None,
                      help="use only the first N settings (quick checks)")
  parser.add_argument("--seed", type=int, default=0, help="eval seed (keep fixed)")
  parser.add_argument("--device", default=None)
  parser.add_argument("--output", type=Path, default=None, help="write results as JSON")
  args = parser.parse_args()
  if args.agent is None:
    args.agent = "trained" if args.checkpoint_file else "chase"
  if args.suites is None:
    args.suites = [] if args.rates else list(DEFAULT_SUITES)
  for rate in args.rates or []:
    for volley in args.volleys:
      args.suites.append(rate_suite_name(rate, volley))
  for suite in args.suites:
    suite_params(suite, [])  # fail early on a typo
  slots = args.slots if args.slots is not None else default_slots(args.suites)

  test = json.loads(args.test_set.read_text())
  settings = test["settings"][: args.limit]
  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  # The task's env cfg (what load_env_cfg would return), with the pool size
  # chosen here. The observation does not depend on the pool size.
  env_cfg = make_slicing_env_cfg(multi_fruit=True, num_fruit_slots=slots)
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
  print(f"[INFO] {args.agent} on {args.test_set} ({len(settings)} settings, "
        f"{slots} fruit slots, {device})")

  results = {}
  for suite in args.suites:
    t0 = time.perf_counter()
    r = run_suite(env, policy, settings, suite, args.seed)
    results[suite] = r
    lo, hi = r["ci95"]
    print(f"  {suite:<20} slice rate {r['slice_rate']:6.1%}  [{lo:.1%}, {hi:.1%}]  "
          f"{r['sliced']:>5}/{r['sliced'] + r['missed']:<5}  "
          f"{r['realized_rate']:5.2f} fruit/s, peak {r['peak_in_air']} in air "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)

  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
      "agent": args.agent,
      "checkpoint": args.checkpoint_file,
      "test_set": str(args.test_set),
      "test_set_seed": test["seed"],
      "num_settings": len(settings),
      "eval_seed": args.seed,
      "slots": slots,
      "nominal_rate": NOMINAL_RATE,
      "training_rate_range": list(TRAINING_RATE_RANGE),
      "training_slots": NUM_FRUIT_SLOTS,
      "suites": results,
    }, indent=1))
    print(f"[INFO] wrote {args.output}")
  env.close()


if __name__ == "__main__":
  main()
