"""Receding-horizon control for the shared mjlab fruit stream."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from fruitninja_common.fruit import FRUIT_RADIUS
from fruitninja_rl.tasks.mdp.fruit_pool import FruitPool, get_fruit_pool
from fruitninja_trajopt.model import ActuatorModel, IiwaModel
from fruitninja_trajopt.planner import PlannerConfig, flight_time_to_height, plan_intercept


class TrajoptFruitPool(FruitPool):
  """Shared fruit pool with a generation counter for each reusable slot."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.spawn_id = torch.zeros_like(self.active, dtype=torch.long)

  def spawn(self, env, env_ids):
    was_active = self.active[env_ids]
    super().spawn(env, env_ids)
    self.spawn_id[env_ids] += self.active[env_ids] & ~was_active


@dataclass
class EpisodePlan:
  last_step: int = -1
  target: tuple[int, int] | None = None  # slot and spawn generation
  actions: np.ndarray | None = None
  start_step: int = 0
  seen_spawn_count: int = -1
  retry_step: int = 0
  plan_time_s: float = 0.0
  planning_attempts: int = 0
  plans_found: int = 0


class MultiFruitPolicy:
  """Commit to one intercept and replan from the measured state when it ends."""

  def __init__(self, env, cfg: PlannerConfig, retry_steps: int = 5):
    self.env = env
    self.cfg = cfg
    self.retry_steps = retry_steps
    self.model = IiwaModel.from_mjcf()
    self.act = ActuatorModel.from_robot(self.model)
    self.fns = self.model.casadi_functions()
    self.pool = get_fruit_pool(env)
    self.episodes = [EpisodePlan() for _ in range(env.num_envs)]

  def __call__(self, _obs=None):
    env, pool = self.env, self.pool
    steps = env.episode_length_buf.cpu().numpy()
    robot = env.scene["robot"]
    q = robot.data.joint_pos.cpu().numpy()
    v = robot.data.joint_vel.cpu().numpy()
    positions = (pool.positions(env) - env.scene.env_origins[:, None]).cpu().numpy()
    velocities = pool.velocities(env).cpu().numpy()
    live = (pool.active & ~pool.sliced).cpu().numpy()
    ids = pool.spawn_id.cpu().numpy()
    spawned = pool.spawned_count.cpu().numpy()
    targets = q.copy()

    for i, step in enumerate(steps):
      episode = self.episodes[i]
      if step < episode.last_step:
        episode = self.episodes[i] = EpisodePlan()
      episode.last_step = int(step)
      if episode.target is not None:
        slot, spawn_id = episode.target
        action_index = step - episode.start_step
        if live[i, slot] and ids[i, slot] == spawn_id and action_index < len(episode.actions):
          targets[i] = episode.actions[action_index]
          continue
        episode.target = None
        episode.actions = None
        episode.retry_step = int(step)

      if step < episode.retry_step and spawned[i] == episode.seen_spawn_count:
        continue
      episode.retry_step = int(step) + self.retry_steps
      episode.seen_spawn_count = int(spawned[i])
      horizon = env.max_episode_length - int(step)
      if self.cfg.max_steps is not None:
        horizon = min(horizon, self.cfg.max_steps)
      if horizon < max(2, self.cfg.min_steps):
        continue
      slots = sorted(
        np.flatnonzero(live[i]),
        key=lambda slot: flight_time_to_height(positions[i, slot], velocities[i, slot], FRUIT_RADIUS),
      )
      remaining_solves = self.cfg.max_solves
      for rank, slot in enumerate(slots):
        if remaining_solves <= 0:
          break
        # Give later fruit a share of the solve budget if the first is infeasible.
        budget = max(1, remaining_solves // (len(slots) - rank))
        cfg = replace(self.cfg, max_steps=horizon, max_solves=budget)
        result = plan_intercept(
          self.model, self.act, q[i], v[i], positions[i, slot], velocities[i, slot], cfg, self.fns
        )
        remaining_solves -= len(result.candidates)
        episode.planning_attempts += 1
        episode.plan_time_s += result.plan_time
        if result.best is not None:
          episode.plans_found += 1
          episode.target = (int(slot), int(ids[i, slot]))
          episode.actions = result.best.actions_abs()
          episode.start_step = int(step)
          targets[i] = episode.actions[0]
          break

    return torch.as_tensor(targets, dtype=torch.float32, device=env.device)
