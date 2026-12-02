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
  planner = planner_type(model, act, cfg, model.casadi_functions(), home)
  arm = NativeArm(cfg.dt, cfg.physics_dt, fruit_slots=NUM_FRUIT_SLOTS)
  validation = NativeArm(cfg.dt, cfg.physics_dt)
  arm.reset(home, np.zeros_like(home))
  stream = FruitStream(args.seed, cfg.physics_dt, args.single)
  ticks = round(args.seconds / cfg.dt)
  gui = nullcontext()
  if args.viewer:
    from fruitninja_intercept.viewer import browser_view

    gui = browser_view(arm.model, args.port)
  durations, control, physics = [], [], []
  overruns = 0
  before = arm.data.site_xpos[arm.blade].copy()
  with gui as publish, ThreadPoolExecutor(max_workers=1) as worker:
    policy = InterceptPolicy(planner, validation, worker, args.lead_steps, args.depth, reference)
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
                 policy(tick, arm.data.qpos, arm.data.qvel, stream.live, ticks, release))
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
  parser.add_argument("--depth", type=int, choices=(1, 2), default=2)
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
