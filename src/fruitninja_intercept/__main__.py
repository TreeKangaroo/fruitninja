"""Run the same interception policy headless or in a local browser."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np

from fruitninja_common import slicing
from fruitninja_common.fruit import (
  FRUIT_RADIUS, NUM_FRUIT_SLOTS, SPAWN_INTERVAL_S, FruitDropRange,
)
from fruitninja_intercept.model import ActuatorModel, IiwaModel, default_joint_pos
from fruitninja_intercept.native import NativeArm
from fruitninja_intercept.planner import FastConfig, FruitBallistic, InterceptPlanner
from fruitninja_intercept.policy import InterceptPolicy


class FruitStream:
  def __init__(self, seed, physics_dt, single):
    self.rng = np.random.default_rng(seed)
    self.physics_dt, self.single = physics_dt, single
    self.ranges = FruitDropRange()
    self.live = {}
    self.spawned = self.sliced = self.missed = 0
    self.peak_live = 0
    self.miss_streak = self.max_miss_streak = 0
    self.next_drop = 0.0

  def spawn(self, t):
    if t < self.next_drop or (self.single and self.live):
      return
    occupied = {key[0] for key in self.live}
    free = next((i for i in range(NUM_FRUIT_SLOTS) if i not in occupied), None)
    self.next_drop = t + self.rng.uniform(*SPAWN_INTERVAL_S)
    if free is None:
      return
    cfg = self.ranges
    p = np.array([self.rng.uniform(*bounds) for bounds in (cfg.x, cfg.y, cfg.z)])
    v = np.array([self.rng.uniform(*bounds) for bounds in (cfg.vx, cfg.vy, cfg.vz)])
    t = float(t)
    self.spawned += 1
    self.live[free, self.spawned] = FruitBallistic(p, v, t, self.physics_dt)
    self.peak_live = max(self.peak_live, len(self.live))

  def resolve(self, before, after, t, dt):
    h = self.physics_dt
    for key, fruit in tuple(self.live.items()):
      t0 = max(fruit.t_obs, t - h)
      t1 = t + dt - h
      hit, _, _ = slicing.check_slice(before, after, fruit.pos(t0), fruit.pos(t1), dt)
      landed = fruit.pos(t1)[2] <= FRUIT_RADIUS
      if hit or landed:
        self.sliced += int(hit)
        self.missed += int(landed and not hit)
        self.miss_streak = 0 if hit else self.miss_streak + 1
        self.max_miss_streak = max(self.max_miss_streak, self.miss_streak)
        del self.live[key]

  def display(self, data, t):
    data.mocap_pos[:] = (0, 0, -5)
    for (slot, _), fruit in self.live.items():
      data.mocap_pos[slot] = fruit.pos(t)


def run(args, planner_type=InterceptPlanner):
  reference = getattr(args, 'reference', False)
  cfg = FastConfig(exhaustive=reference)
  model = IiwaModel.from_mjcf()
  home = default_joint_pos()
  act = ActuatorModel.from_robot(model)
  fns = model.casadi_functions()
  planner = planner_type(model, act, cfg, fns, home)
  generated = getattr(args, "generated_arm", False)
  if generated:
    from fruitninja_intercept.compiled import compile_arm_functions

    planner.kin.use_generated(compile_arm_functions(fns))
  arm = NativeArm(cfg.dt, cfg.physics_dt, fruit_slots=NUM_FRUIT_SLOTS)
  validation = NativeArm(cfg.dt, cfg.physics_dt, fast_validation=generated)
  arm.reset(home, np.zeros_like(home))
  stream = FruitStream(args.seed, cfg.physics_dt, args.single)
  ticks = round(args.seconds / cfg.dt)
  gui = nullcontext()
  if args.viewer:
    from fruitninja_intercept.viewer import browser_view

    gui = browser_view(arm.model, args.port)
  durations, control, physics = [], [], []
  overruns = 0
  idle_ticks = max_idle_ticks = 0
  idle_reposition = getattr(args, "idle_reposition", False)
  before = arm.data.site_xpos[arm.blade].copy()
  with gui as publish, ThreadPoolExecutor(max_workers=1) as worker:
    policy = InterceptPolicy(planner, validation, worker, args.lead_steps, args.depth, reference,
                             first_feasible=getattr(args, "first_feasible", False))
    if publish is not None:
      publish(arm.data)
    epoch = time.perf_counter()
    for tick in range(ticks):
      release = epoch + tick * cfg.dt
      if not reference:
        time.sleep(max(0.0, release - time.perf_counter()))
      started = time.perf_counter()
      t = tick * cfg.dt
      stream.spawn(t)
      command = (planner.hold(arm.data.qpos) if getattr(args, "no_planning", False) else
                 policy(tick, arm.data.qpos, arm.data.qvel, stream.live, ticks, release,
                        stream.miss_streak if idle_reposition else 0))
      idle_ticks = idle_ticks + 1 if stream.live and policy.active is None else 0
      max_idle_ticks = max(max_idle_ticks, idle_ticks)
      control.append(time.perf_counter() - started)
      if reference and policy.pending is not None:
        policy.pending[-1].result()
      physics_start = time.perf_counter()
      after = arm.step(command)
      stream.resolve(before, after, t, cfg.dt)
      before = after
      physics.append(time.perf_counter() - physics_start)
      # Publish at 25 Hz while commands and physics retain their original rates.
      if publish is not None and tick % 2 == 0:
        stream.display(arm.data, t + cfg.dt)
        publish(arm.data)
      now = time.perf_counter()
      durations.append(now - started)
      overruns += not reference and now > release + cfg.dt
    wall = time.perf_counter() - epoch
  accepted = [row["handoff_s"] for row in policy.records if row["accepted"]]
  statuses = {name: sum(row["status"] == name for row in policy.records)
              for name in sorted({row["status"] for row in policy.records})}
  searches = [row["search_s"] for row in policy.records]
  statuses["unfinished_at_end"] = int(policy.pending is not None)
  result = {
    "spawned": stream.spawned, "sliced": stream.sliced, "missed": stream.missed,
    "peak_in_flight": stream.peak_live,
    "longest_miss_streak": stream.max_miss_streak,
    "longest_idle_with_fruit_s": max_idle_ticks * cfg.dt,
    "repositions_started": policy.repositions_started,
    "slice_rate": stream.sliced / max(1, stream.sliced + stream.missed),
    "sim_s": len(durations) * cfg.dt, "wall_s": wall, "tick_overruns": overruns,
    "tick_compute_ms_p95": float(np.percentile(durations, 95) * 1000) if durations else None,
    "control_ms_p95": float(np.percentile(control, 95) * 1000) if control else None,
    "physics_ms_p95": float(np.percentile(physics, 95) * 1000) if physics else None,
    "handoff_ms": (dict(zip(("p50", "p95", "p99"),
                           (np.percentile(accepted, [50, 95, 99]) * 1000).tolist(), strict=True))
                   if accepted else None),
    "search_ms_p95": float(np.percentile(searches, 95) * 1000) if searches else None,
    "two_cut_plans": sum(row["accepted"] and row["planned_cuts"] == 2 for row in policy.records),
    "statuses": statuses, "requests": policy.records,
  }
  return result


def main(planner_type=InterceptPlanner, description=__doc__):
  parser = argparse.ArgumentParser(description=description)
  parser.add_argument("--viewer", action="store_true", help="serve the viewer on localhost")
  parser.add_argument("--port", type=int, default=8080, help="localhost viewer port")
  parser.add_argument("--single", action="store_true", help="allow only one fruit in flight")
  parser.add_argument("--seconds", type=float, default=10)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--lead-steps", type=int, default=2)
  parser.add_argument("--idle-reposition", action="store_true",
                      help="try a verified move toward ready after three consecutive misses")
  parser.add_argument("--generated-arm", action="store_true",
                      help="use experimental generated C routines and prepared MPC validation")
  parser.add_argument("--depth", type=int, choices=(1, 2), default=2)
  parser.add_argument("--first-feasible", action="store_true",
                      help="take the first verified two-cut sequence, or the first verified single cut")
  parser.add_argument("--no-planning", action="store_true", help="measure the idle simulation")
  parser.add_argument("--reference", action="store_true", help="run a wider, offline reference search")
  parser.add_argument("--out", type=Path)
  args = parser.parse_args()
  if not np.isfinite(args.seconds) or args.seconds < 0.02 or args.lead_steps < 1:
    parser.error("provide at least 0.02 seconds and a positive planning lead")
  if args.viewer and not 1 <= args.port <= 65535:
    parser.error("--port must be between 1 and 65535")
  if args.reference and args.viewer:
    parser.error('--reference is headless only')
  result = run(args, planner_type)
  print(json.dumps({k: v for k, v in result.items() if k != "requests"}, indent=2))
  if args.out is not None:
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
  main()
