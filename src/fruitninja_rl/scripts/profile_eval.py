"""Profile a policy: time to intercept each fruit, and the computation behind it.

  # Trained policy (latency is only meaningful with one env, the default)
  uv run python -m fruitninja_rl.scripts.profile_eval \\
      --checkpoint-file logs/rsl_rl/iiwa_slice/<run>/model_<N>.pt --episodes 10

  # Scripted chaser from smoke_test (no checkpoint needed), plus extras
  uv run python -m fruitninja_rl.scripts.profile_eval --agent chase \\
      --flops --torch-profile logs/profile --output logs/profile/chase.json

Two clocks are reported separately (proposal: "time for motion traversal" and
"time for processing/computation"):

  * Motion traversal [sim time]: per sliced fruit, the time from its release
    (spawn) to the step in which it was cut. Resolution is one control step
    (env.step_dt = 20 ms). Independent of how fast this machine is.
  * Computation [wall clock]: time spent inside the policy call only (the
    decision), measured with perf_counter around a CUDA-synchronized call.
    The simulator step (env.step) is timed too but reported apart: it is the
    same for every approach and not part of any approach's cost.

Per sliced fruit, "compute" is the policy time summed over every decision made
while that fruit was in the air, and "end-to-end" is traversal + compute, i.e.
a sense-plan-act model where the arm waits for each decision. With several
fruit in the air, one decision counts toward each of them.

Optional: --flops counts FLOPs of one policy call (torch.utils.flop_counter),
--torch-profile DIR runs torch.profiler over a few steps and writes a Chrome /
Perfetto trace (open at https://ui.perfetto.dev) plus an operator table.

To profile trajectory optimization the same way, make the planner a callable
``policy(obs) -> action`` and add it as an --agent choice.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from fruitninja_rl.scripts.smoke_test import chase_fruit
from fruitninja_rl.tasks import MULTI_FRUIT_TASK, SINGLE_FRUIT_TASK
from fruitninja_rl.tasks.mdp import get_fruit_pool
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASKS = {"multi": MULTI_FRUIT_TASK, "single": SINGLE_FRUIT_TASK}


def _sync(device: torch.device) -> None:
  if device.type == "cuda":
    torch.cuda.synchronize(device)


def timed(device: torch.device, fn, *args):
  """(fn(*args), wall seconds), waiting for queued GPU work on both ends."""
  _sync(device)
  t0 = time.perf_counter()
  out = fn(*args)
  _sync(device)
  return out, time.perf_counter() - t0


def make_policy(args, env: RslRlVecEnvWrapper, task_id: str, device: str):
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
  policy = runner.get_inference_policy(device=device)

  def act(obs):
    with torch.inference_mode():
      return policy(obs)

  return act


def summarize(xs: list[float], scale: float = 1.0) -> dict[str, float]:
  if not xs:
    return {"n": 0}
  ys = sorted(x * scale for x in xs)
  return {
    "n": len(ys),
    "mean": statistics.fmean(ys),
    "std": statistics.pstdev(ys),
    "median": statistics.median(ys),
    "p95": ys[min(len(ys) - 1, int(0.95 * len(ys)))],
    "max": ys[-1],
  }


def _fmt(name: str, s: dict[str, float], unit: str) -> str:
  if s["n"] == 0:
    return f"  {name:<28} (none)"
  return (
    f"  {name:<28} mean {s['mean']:8.3f}  median {s['median']:8.3f}  "
    f"p95 {s['p95']:8.3f}  max {s['max']:8.3f} {unit}  (n={s['n']})"
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--fruit-mode", choices=sorted(TASKS), default="multi")
  parser.add_argument("--agent", choices=["trained", "chase", "zero"], default=None,
                      help="default: trained if --checkpoint-file is given, else chase")
  parser.add_argument("--checkpoint-file", default=None)
  parser.add_argument("--episodes", type=int, default=5)
  parser.add_argument("--num-envs", type=int, default=1,
                      help="keep at 1 for per-decision latency; >1 times the whole batch")
  parser.add_argument("--device", default=None)
  parser.add_argument("--warmup-steps", type=int, default=50,
                      help="untimed steps first (CUDA/JIT warmup)")
  parser.add_argument("--flops", action="store_true", help="count FLOPs of one policy call")
  parser.add_argument("--torch-profile", default=None, metavar="DIR",
                      help="also run torch.profiler and write a trace to DIR")
  parser.add_argument("--profile-steps", type=int, default=20,
                      help="steps under torch.profiler (the trace grows ~2-3 MB/step)")
  parser.add_argument("--output", default=None, help="write summary + raw samples as JSON")
  args = parser.parse_args()
  if args.agent is None:
    args.agent = "trained" if args.checkpoint_file else "chase"

  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  task_id = TASKS[args.fruit_mode]
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = args.num_envs
  agent_cfg = load_rl_cfg(task_id)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(env_cfg, device=device),
                           clip_actions=agent_cfg.clip_actions)
  raw = env.unwrapped
  dev = env.device
  policy = make_policy(args, env, task_id, device)
  pool = get_fruit_pool(raw)
  print(f"[INFO] task {task_id}, agent {args.agent}, {args.num_envs} env(s) on {device}, "
        f"step_dt {raw.step_dt * 1e3:.0f} ms")

  # Warmup, then start from a fresh episode.
  obs = env.get_observations()
  for _ in range(args.warmup_steps):
    obs, *_ = env.step(policy(obs))
  obs, _ = env.reset()

  policy_s: list[float] = []  # wall time per decision
  sim_s: list[float] = []  # wall time per env.step (simulator, reported apart)
  intercept_s: list[float] = []  # per sliced fruit, sim time spawn -> slice
  compute_s: list[float] = []  # per sliced fruit, policy wall time while in the air
  sliced = missed = 0
  spawned = int(pool.active.sum())  # the first drop of the episode
  # Policy time accumulated per fruit slot since that fruit's spawn.
  accum = torch.zeros(raw.num_envs, pool.active.shape[1], device=dev)

  episodes_done = 0
  wall0 = time.perf_counter()
  while episodes_done < args.episodes:
    in_air = pool.active.float()
    action, t_pol = timed(dev, policy, obs)
    (obs, _, dones, _), t_sim = timed(dev, env.step, action)
    policy_s.append(t_pol)
    sim_s.append(t_sim)
    accum += in_air * t_pol

    hits = pool.new_hits
    if hits.any():
      intercept_s += pool.new_intercept_times[hits].tolist()
      compute_s += accum[hits].tolist()
    sliced += int(pool.new_slices.sum())
    missed += int(pool.new_misses.sum())
    # Fresh fruit (interval spawns and post-reset drops) start at age 0.
    fresh = pool.active & (pool.age_steps == 0)
    spawned += int(fresh.sum())
    accum[hits | fresh] = 0.0
    if dones.any():
      episodes_done += int(dones.sum())
      print(f"[INFO] episode {episodes_done}/{args.episodes} done "
            f"({time.perf_counter() - wall0:.0f} s, {sliced} sliced so far)", flush=True)
  wall_total = time.perf_counter() - wall0

  end_to_end = [a + b for a, b in zip(intercept_s, compute_s, strict=True)]
  finished = sliced + missed
  results = {
    "task": task_id,
    "agent": args.agent,
    "checkpoint": args.checkpoint_file,
    "num_envs": args.num_envs,
    "device": device,
    "episodes": episodes_done,
    "steps": len(policy_s),
    "fruits": {"spawned": spawned, "sliced": sliced, "missed": missed,
               "slice_rate": sliced / finished if finished else 0.0},
    "intercept_time_s": summarize(intercept_s),
    "compute_per_fruit_ms": summarize(compute_s, 1e3),
    "end_to_end_per_fruit_s": summarize(end_to_end),
    "policy_latency_ms": summarize(policy_s, 1e3),
    "sim_step_ms": summarize(sim_s, 1e3),
    "wall_total_s": wall_total,
  }

  if args.flops:
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with counter:
      policy(obs)
    results["policy_flops_per_call"] = counter.get_total_flops()

  print(f"\n{episodes_done} episode(s), {len(policy_s)} steps, "
        f"{sliced} sliced / {missed} missed / {spawned} spawned "
        f"(slice rate {results['fruits']['slice_rate']:.0%})")
  print("Motion traversal (sim time, per sliced fruit):")
  print(_fmt("spawn -> slice", results["intercept_time_s"], "s"))
  print("Computation (wall clock):")
  print(_fmt("per decision", results["policy_latency_ms"], "ms"))
  print(_fmt("per sliced fruit", results["compute_per_fruit_ms"], "ms"))
  if "policy_flops_per_call" in results:
    print(f"  {'FLOPs per decision':<28} {results['policy_flops_per_call']:,}")
  print("End-to-end (traversal + compute, per sliced fruit):")
  print(_fmt("total", results["end_to_end_per_fruit_s"], "s"))
  print("Simulator (not part of either approach's cost):")
  print(_fmt("env.step", results["sim_step_ms"], "ms"))

  if args.output:
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    results["raw"] = {"intercept_time_s": intercept_s, "compute_per_fruit_s": compute_s,
                      "policy_latency_s": policy_s, "sim_step_s": sim_s}
    out.write_text(json.dumps(results, indent=2))
    print(f"[INFO] wrote {out}")

  if args.torch_profile:
    print(f"[INFO] running torch.profiler for {args.profile_steps} steps...", flush=True)
    from torch.profiler import ProfilerActivity, profile, record_function

    out_dir = Path(args.torch_profile)
    out_dir.mkdir(parents=True, exist_ok=True)
    activities = [ProfilerActivity.CPU]
    if dev.type == "cuda":
      activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
      for _ in range(args.profile_steps):
        with record_function("policy"):
          action = policy(obs)
        with record_function("env.step"):
          obs, *_ = env.step(action)
    trace = out_dir / f"trace_{args.agent}_{args.fruit_mode}.json"
    prof.export_chrome_trace(str(trace))
    sort = "cuda_time_total" if dev.type == "cuda" else "cpu_time_total"
    print(f"\ntorch.profiler over {args.profile_steps} steps (trace: {trace}):")
    print(prof.key_averages().table(sort_by=sort, row_limit=15))

  env.close()


if __name__ == "__main__":
  main()
