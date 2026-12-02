"""Plan with trajectory optimization and score replay with the RL fruit pool.

  uv run python -m fruitninja_trajopt.evaluate --num-fruits 32 --device cpu

The evaluator uses the RL task's physics, fruit drops, and cut detection with
absolute joint-position targets. Use ``--fruit-mode multi`` for the fruit stream.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fruitninja_common import slicing
from fruitninja_common.robot import JOINT_NAMES
from fruitninja_rl.tasks.mdp.fruit_pool import get_fruit_pool
from fruitninja_rl.tasks.slicing_env_cfg import make_slicing_env_cfg
from fruitninja_trajopt.collocation import TrajOptConfig
from fruitninja_trajopt.model import (
  BLADE_UP_READY_POS,
  ActuatorModel,
  IiwaModel,
  default_joint_pos,
)
from fruitninja_trajopt.multi_fruit import MultiFruitPolicy, TrajoptFruitPool
from fruitninja_trajopt.planner import PlannerConfig, plan_intercept
from fruitninja_trajopt.replay import ReplayRecorder
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg


def make_trajopt_env_cfg(
  num_envs: int, ready_pose, reset_noise: float | None, *, multi_fruit: bool = False,
  spawn_interval_s: tuple[float, float] | None = None,
):
  cfg = make_slicing_env_cfg(multi_fruit=multi_fruit)
  if multi_fruit:
    cfg.events["fruit_pool"].func = TrajoptFruitPool
    if spawn_interval_s is not None:
      cfg.events["spawn_fruit"].interval_range_s = spawn_interval_s
  cfg.scene.num_envs = num_envs
  # Absolute joint-position targets (no default offset), straight to the PD actuators.
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=1.0,
      use_default_offset=False,
    )
  }
  cfg.scene.entities["robot"].init_state.joint_pos = dict(
    zip(JOINT_NAMES, (float(x) for x in ready_pose), strict=True)
  )
  if reset_noise is not None:
    cfg.events["reset_robot_joints"].params["position_range"] = (-reset_noise, reset_noise)
  return cfg


def add_planning_options(ap):
  ap.add_argument("--ready-pose", choices=("blade_up", "current"), default="current")
  ap.add_argument("--reset-noise", type=float, help="joint offset in rad (default: shared RL setting)")
  ap.add_argument("--spawn-interval", nargs=2, type=float, metavar=("MIN_S", "MAX_S"))
  ap.add_argument("--stride", type=int, default=2)
  ap.add_argument("--max-solves", type=int, default=6)
  ap.add_argument("--min-steps", type=int, default=8, help="earliest intercept in control steps")
  ap.add_argument("--select", choices=("min_cost", "earliest"), default="min_cost")
  ap.add_argument("--plan-hit-radius", type=float, default=slicing.HIT_RADIUS)
  ap.add_argument("--plan-min-speed", type=float, default=slicing.MIN_BLADE_SPEED)


def parse_planning_options(ap, args):
  if min(args.stride, args.max_solves) < 1 or args.min_steps < 2:
    ap.error("stride and max-solves must be positive and min-steps must be at least 2")
  if args.reset_noise is not None and not args.reset_noise >= 0:
    ap.error("reset-noise must be nonnegative")
  if not 0 < args.plan_hit_radius <= slicing.HIT_RADIUS:
    ap.error(f"plan-hit-radius must be positive and at most {slicing.HIT_RADIUS} m")
  if not np.isfinite(args.plan_min_speed) or args.plan_min_speed < slicing.MIN_BLADE_SPEED:
    ap.error(f"plan-min-speed must be finite and at least {slicing.MIN_BLADE_SPEED} m/s")
  if args.spawn_interval is not None:
    lo, hi = args.spawn_interval
    if args.fruit_mode != "multi" or not 0 < lo <= hi < float("inf"):
      ap.error("spawn-interval requires multi mode and 0 < MIN_S <= MAX_S")
  ready = BLADE_UP_READY_POS if args.ready_pose == "blade_up" else default_joint_pos()
  return ready, tuple(args.spawn_interval) if args.spawn_interval is not None else None


def planner_config(env, args) -> PlannerConfig:
  return PlannerConfig(
    traj=TrajOptConfig(dt=env.step_dt, hit_eps=args.plan_hit_radius, min_speed=args.plan_min_speed),
    stride=args.stride,
    max_solves=args.max_solves,
    min_steps=args.min_steps,
    select=args.select,
  )


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--fruit-mode", choices=("single", "multi"), default="single")
  ap.add_argument("--num-fruits", type=int, help="single-fruit batch size (default 16)")
  ap.add_argument("--num-episodes", type=int, help="multi-fruit batch size (default 1)")
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--seed", type=int, default=0)
  add_planning_options(ap)
  ap.add_argument("--out", default=None, help="write detailed results as JSON")
  ap.add_argument("--record-replay", metavar="FILE", help="save joint targets for viewer replay")
  args = ap.parse_args()
  if args.out and args.record_replay:
    if Path(args.out).resolve() == Path(args.record_replay).resolve():
      ap.error("--out and --record-replay require different files")
  multi = args.fruit_mode == "multi"
  if multi and args.num_fruits is not None:
    ap.error("use --num-episodes with --fruit-mode multi")
  if not multi and args.num_episodes is not None:
    ap.error("--num-episodes requires --fruit-mode multi")
  n = args.num_episodes if multi else args.num_fruits
  if n is None:
    n = 1 if multi else 16
  if n < 1:
    ap.error("batch size must be positive")
  ready, spawn_interval = parse_planning_options(ap, args)
  env_cfg = make_trajopt_env_cfg(
    n, ready, args.reset_noise, multi_fruit=multi, spawn_interval_s=spawn_interval
  )
  env_cfg.seed = args.seed
  if multi:
    env_cfg.auto_reset = False  # all stream episodes end on the same timeout
  env = ManagerBasedRlEnv(env_cfg, device=args.device)
  try:
    env.reset(seed=env_cfg.seed)
    cfg = planner_config(env, args)
    recorder = ReplayRecorder(env, args.record_replay, args) if args.record_replay else None
    if multi:
      evaluate_multi(env, cfg, args, recorder=recorder)
    else:
      evaluate_single(env, cfg, args, recorder=recorder)
    if recorder is not None:
      recorder.save()
  finally:
    env.close()


def evaluate_single(env, cfg: PlannerConfig, args, *, recorder=None) -> None:
  n = env.num_envs

  # --- read the privileged state (robot base frame = env origin) ------------------
  robot = env.scene["robot"]
  pool = get_fruit_pool(env)
  origins = env.scene.env_origins
  q0 = robot.data.joint_pos.cpu().numpy()
  qd0 = robot.data.joint_vel.cpu().numpy()
  # The first spawn after reset always takes slot zero.
  p0 = (pool.positions(env)[:, 0] - origins).cpu().numpy()
  v0 = pool.velocities(env)[:, 0].cpu().numpy()
  print(f"fruit z range at reset: {p0[:, 2].min():.2f}-{p0[:, 2].max():.2f} m")

  # --- plan ------------------------------------------------------------------------------
  model = IiwaModel.from_mjcf()
  act = ActuatorModel.from_robot(model)
  fns = model.casadi_functions()
  plans, plan_times = [], []
  for i in range(n):
    res = plan_intercept(model, act, q0[i], qd0[i], p0[i], v0[i], cfg, fns)
    plans.append(res)
    plan_times.append(res.plan_time)
    tag = f"T={res.best.T:.2f}s" if res.best else "no plan"
    print(f"[{i:3d}] {tag:12s} ({res.plan_time:.1f}s)")

  # --- replay open loop (no plan -> the arm just holds its pose) -----------------------
  n_steps = env.max_episode_length
  actions = np.tile(q0[:, None, :], (1, n_steps, 1))
  for i, res in enumerate(plans):
    if res.best is not None:
      a = res.best.actions_abs()[:n_steps]
      actions[i, : len(a)] = a
      actions[i, len(a) :] = a[-1]
  actions_t = torch.as_tensor(actions, dtype=torch.float32, device=env.device)

  sliced = torch.zeros(n, dtype=torch.bool, device=env.device)
  finished = torch.zeros_like(sliced)
  closest = torch.full((n,), float("inf"), device=env.device)
  slice_step = torch.full((n,), -1, dtype=torch.long, device=env.device)
  tm = env.termination_manager
  step = env.step if recorder is None else recorder.step
  for k in range(n_steps):
    step(actions_t[:, k])
    active = ~finished
    if k >= 1:  # the pool starts comparing samples on the second step
      closest = torch.where(active, torch.minimum(closest, pool.closest_distance[:, 0]), closest)
    # Auto-reset clears episode counters. These outputs still describe the step
    # that just completed, including a cut on the terminal step.
    newly = active & (pool.new_slices > 0)
    slice_step = torch.where(newly, torch.full_like(slice_step, k + 1), slice_step)
    sliced |= newly
    finished |= tm.get_term("fruit_resolved") | tm.get_term("time_out")
    if bool(finished.all()):
      break

  # --- report -----------------------------------------------------------------------------
  planned = np.array([r.success for r in plans])
  sim = sliced.cpu().numpy()
  summary = {
    "num_fruits": n,
    "ready_pose": args.ready_pose,
    "plan_found": float(planned.mean()),
    "sim_slice_rate": float(sim.mean()),
    "sim_slice_rate_given_plan": float(sim[planned].mean()) if planned.any() else float("nan"),
    "mean_plan_time_s": float(np.mean(plan_times)),
    "max_plan_time_s": float(np.max(plan_times)),
    "mean_nlp_time_s": float(np.mean([r.nlp_time for r in plans])),
    "mean_ik_time_s": float(np.mean([r.ik_time for r in plans])),
  }
  print(json.dumps(summary, indent=2))
  if args.out:
    per_fruit = [
      {
        "fruit_p0": p0[i].tolist(),
        "plan_found": bool(planned[i]),
        "T": plans[i].best.T if plans[i].best else None,
        "plan_check": plans[i].best.check if plans[i].best else None,
        "sim_sliced": bool(sim[i]),
        "sim_slice_step": int(slice_step[i]),
        "sim_closest_distance": float(closest[i]),
        "plan_time_s": plan_times[i],
      }
      for i in range(n)
    ]
    with open(args.out, "w") as f:
      json.dump({"summary": summary, "fruits": per_fruit}, f, indent=2)


def evaluate_multi(env, cfg: PlannerConfig, args, *, recorder=None) -> None:
  policy = MultiFruitPolicy(env, cfg)
  in_air_sum = torch.zeros_like(policy.pool.spawned_count)
  overlap_steps = torch.zeros_like(in_air_sum)
  peak_in_air = torch.zeros_like(in_air_sum)
  peak_blade_speed = torch.zeros(env.num_envs, device=env.device)
  step = env.step if recorder is None else recorder.step
  for _ in range(env.max_episode_length):
    step(policy())
    in_air = policy.pool.active.sum(dim=1)
    in_air_sum += in_air
    overlap_steps += in_air >= 2
    peak_in_air = torch.maximum(peak_in_air, in_air)
    peak_blade_speed = torch.maximum(peak_blade_speed, policy.pool.blade_speed)

  episodes = []
  for i, planning in enumerate(policy.episodes):
    # Match the RL metrics sampled on the final step, before interval spawning.
    metrics = {
      name: value
      for name, (value,) in env.metrics_manager.get_active_iterable_terms(i)
    }
    episodes.append({
      "fruits_spawned": int(metrics["fruits_spawned"]),
      "fruits_sliced": int(metrics["fruits_sliced"]),
      "fruits_missed": int(metrics["fruits_missed"]),
      "slice_rate": metrics["slice_rate"],
      "plan_time_s": planning.plan_time_s,
      "planning_attempts": planning.planning_attempts,
      "plans_found": planning.plans_found,
      "mean_fruits_in_air": in_air_sum[i].item() / env.max_episode_length,
      "overlap_fraction": overlap_steps[i].item() / env.max_episode_length,
      "peak_fruits_in_air": peak_in_air[i].item(),
      "peak_blade_speed_m_s": peak_blade_speed[i].item(),
    })
  summary = {
    "num_episodes": len(episodes),
    "ready_pose": args.ready_pose,
    "fruits_spawned": sum(e["fruits_spawned"] for e in episodes),
    "fruits_sliced": sum(e["fruits_sliced"] for e in episodes),
    "fruits_missed": sum(e["fruits_missed"] for e in episodes),
    "mean_episode_slice_rate": float(np.mean([e["slice_rate"] for e in episodes])),
    "mean_episode_plan_time_s": float(np.mean([e["plan_time_s"] for e in episodes])),
    "mean_fruits_in_air": float(np.mean([e["mean_fruits_in_air"] for e in episodes])),
    "mean_overlap_fraction": float(np.mean([e["overlap_fraction"] for e in episodes])),
  }
  print(json.dumps(summary, indent=2))
  if args.out:
    with open(args.out, "w") as f:
      json.dump({"summary": summary, "episodes": episodes}, f, indent=2)


if __name__ == "__main__":
  main()
