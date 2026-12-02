"""A pool of falling fruit, spawned over the course of one episode.

One episode is a stream of fruit. Each env owns a pool of fruit bodies
(``fruit_0`` ...; ``NUM_FRUIT_SLOTS`` by default, ``num_fruit_slots`` in
``make_slicing_env_cfg``) that are reused: a spawn takes a free slot, drops it
from a random point, and the slot becomes free again once that fruit hits the
floor. The pool size caps the fruit in the air at once: a spawn is skipped
while every slot is busy. Fruit do not collide with anything; slicing is purely geometric
(``slicing.check_slice``), so a sliced fruit keeps falling undisturbed.

Per fruit: unsliced (red) -> sliced (green, still falling) -> landed (hidden,
slot free). Every slot has two bodies, a red ``fruit_k`` and a green
``sliced_fruit_k``. Only one of them is in play at a time; the other is parked
under the floor, out of sight. Cutting a fruit hands its position and velocity
to the green twin, so the fall continues unchanged. (Recoloring one body with
per-env ``geom_rgba`` would work for the offscreen renderer, but the viser
viewer rebuilds every mesh whenever a color changes.)

The pool is a class-based *reset* event (``mdp.FruitPool``, named
``"fruit_pool"`` in the env cfg): calling it clears the env's state and spawns
the first fruit. Later spawns come from the per-step event ``spawn_fruit``,
which counts down each env's own gap (``spawn_interval_s`` scaled by the
domain-randomized ``gap_scale``). Rewards, observations and metrics find the
instance with ``get_fruit_pool``.

Per-env parameters (fruit radius = hit radius, minimum blade speed, gap scale)
come from the ``domain_rand`` event (``mdp.domain_rand``) when the env has one.

Replay mode (``set_schedule``): instead of drawing throws at random, each env
replays a fixed list of (step, start state) throws. The held-out test set
(scripts/make_test_set.py) uses it so that every policy faces exactly the same
fruit. Fruit fall to the floor whether or not they are cut, so which throws get
skipped for lack of a free slot does not depend on the policy either.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fruitninja_common import slicing
from fruitninja_common.fruit import SPAWN_INTERVAL_S, FruitDropRange

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

__all__ = ["FruitPool", "get_fruit_pool", "spawn_fruit"]

# History kept for the delayed fruit observation: lags 0..HISTORY-1 policy steps.
HISTORY = 9  # = domain_rand.MAX_LAG + 1

POOL_TERM_NAME = "fruit_pool"
PARK_HEIGHT = -5.0  # [m] below the floor, relative to the env origin


class FruitPool:
  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self.names: tuple[str, ...] = tuple(p["fruit_names"])  # red bodies
    self.sliced_names: tuple[str, ...] = tuple(p["sliced_fruit_names"])  # green twins
    trajectories: list[FruitDropRange] = list(p["trajectories"].values())
    self.ee_cfg = p["asset_cfg"]
    self.hit_radius: float = p.get("hit_radius", slicing.HIT_RADIUS)
    self.min_blade_speed: float = p.get("min_blade_speed", slicing.MIN_BLADE_SPEED)
    # Multi-fruit: the gap between throws [s], before the per-env gap_scale.
    self.spawn_interval_s: tuple[float, float] | None = (
      tuple(p.get("spawn_interval_s", SPAWN_INTERVAL_S)) if p.get("multi_fruit", True) else None
    )
    self.step_dt = env.step_dt
    n, k, dev = env.num_envs, len(self.names), env.device
    # One row per trajectory type: (types, 6, 2) for x, y, z, vx, vy, vz by lo, hi.
    self.drop_bounds = torch.tensor(
      [[t.x, t.y, t.z, t.vx, t.vy, t.vz] for t in trajectories], device=dev
    )
    self.drop_weights = torch.tensor(
      [t.weight for t in trajectories], dtype=torch.float, device=dev
    )

    # Per-fruit state, (envs, slots).
    self.active = torch.zeros(n, k, dtype=torch.bool, device=dev)  # in the air
    self.sliced = torch.zeros(n, k, dtype=torch.bool, device=dev)
    self.prev_fruit_pos = torch.zeros(n, k, 3, device=dev)
    # Control steps since the fruit was released (time to intercept = age * step_dt).
    self.age_steps = torch.zeros(n, k, dtype=torch.long, device=dev)
    # Per-episode counters, (envs,).
    self.spawned_count = torch.zeros(n, dtype=torch.long, device=dev)
    self.sliced_count = torch.zeros(n, dtype=torch.long, device=dev)
    self.missed_count = torch.zeros(n, dtype=torch.long, device=dev)
    # Throws dropped because every slot was busy (the pool-size cap).
    self.skipped_count = torch.zeros(n, dtype=torch.long, device=dev)
    # Sum over this episode's sliced fruit of their spawn-to-slice time [s].
    self.intercept_time_sum = torch.zeros(n, device=dev)
    # Blade state at the previous step. False right after a reset (no previous
    # step to compare to, so no cut can be detected on the first step).
    self.prev_blade_pos = torch.zeros(n, 3, device=dev)
    self.has_prev = torch.zeros(n, dtype=torch.bool, device=dev)
    # Outputs of the latest update().
    self.new_slices = torch.zeros(n, device=dev)  # fruit sliced this step
    self.new_misses = torch.zeros(n, device=dev)  # unsliced fruit that landed this step
    self.blade_speed = torch.zeros(n, device=dev)
    # Per fruit (envs, slots): sliced this step, and if so its spawn-to-slice
    # time [s] (0 elsewhere). Sim time, a multiple of step_dt.
    self.new_hits = torch.zeros(n, k, dtype=torch.bool, device=dev)
    self.new_intercept_times = torch.zeros(n, k, device=dev)
    # For reward shaping: the fruit that were in the air and unsliced at the
    # start of the step (mask), with their positions/velocities at the end of it.
    self.shaping_mask = torch.zeros(n, k, device=dev)  # float 0/1
    self.shaping_pos = torch.zeros(n, k, 3, device=dev)
    self.shaping_vel = torch.zeros(n, k, 3, device=dev)

    # Steps until the next throw (multi-fruit, random mode).
    self.steps_to_spawn = torch.zeros(n, dtype=torch.long, device=dev)
    # Replay mode (set_schedule): per env, throw steps (n, S), start states
    # (n, S, 6) and how many throws are valid (n,); ptr = next throw.
    self.schedule: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    self.schedule_ptr = torch.zeros(n, dtype=torch.long, device=dev)

    # What the fruit looked like over the last HISTORY observations (newest
    # first), for the delayed observation; see observed_fruit().
    self.hist_pos = torch.zeros(n, HISTORY, k, 3, device=dev)
    self.hist_vel = torch.zeros(n, HISTORY, k, 3, device=dev)
    self.hist_candidate = torch.zeros(n, HISTORY, k, dtype=torch.bool, device=dev)
    self.hist_len = torch.zeros(n, dtype=torch.long, device=dev)
    self._observed_at = -1

    self._updated_at = -1

  # Reset event: wipe this env's fruit and drop the first one.

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, **_) -> None:
    self.active[env_ids] = False
    self.sliced[env_ids] = False
    self.spawned_count[env_ids] = 0
    self.sliced_count[env_ids] = 0
    self.missed_count[env_ids] = 0
    self.skipped_count[env_ids] = 0
    self.intercept_time_sum[env_ids] = 0.0
    self.has_prev[env_ids] = False
    self.hist_len[env_ids] = 0
    for k in range(len(self.names)):
      self._park(env, k, env_ids)
    if self.schedule is not None:
      self.schedule_ptr[env_ids] = 0
      self._replay(env, env_ids, step=0)
    else:
      self.spawn(env, env_ids)
      if self.spawn_interval_s is not None:
        self.steps_to_spawn[env_ids] = self._sample_gap_steps(env, env_ids)

  # Per-env parameters (domain randomization), nominal without a domain_rand term.

  def _param(self, env: ManagerBasedRlEnv, name: str, default: float) -> torch.Tensor:
    from .domain_rand import find_domain_rand

    dr = find_domain_rand(env)
    if dr is not None:
      return dr.values[name]
    return torch.full((env.num_envs,), default, device=env.device)

  def fruit_radius(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """(envs,) fruit radius [m], which is also the hit radius."""
    return self._param(env, "fruit_radius", self.hit_radius)

  # Throw timing.

  def _sample_gap_steps(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
    lo, hi = self.spawn_interval_s
    gap_s = (lo + (hi - lo) * torch.rand(len(env_ids), device=env.device)) * self._param(
      env, "gap_scale", 1.0
    )[env_ids]
    return (gap_s / self.step_dt).round().long().clamp_min(1)

  def tick(self, env: ManagerBasedRlEnv) -> None:
    """Per-step event: throw the next fruit wherever it is due."""
    if self.schedule is not None:
      due = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
      self._replay(env, due.nonzero().squeeze(-1), step=env.episode_length_buf)
      return
    if self.spawn_interval_s is None:
      return
    self.steps_to_spawn -= 1
    due = (self.steps_to_spawn <= 0).nonzero().squeeze(-1)
    if due.numel() > 0:
      self.spawn(env, due)
      self.steps_to_spawn[due] = self._sample_gap_steps(env, due)

  def set_schedule(
    self, steps: torch.Tensor, starts: torch.Tensor, counts: torch.Tensor
  ) -> None:
    """Switch to replay mode: env i throws ``starts[i, j]`` (x, y, z, vx, vy, vz in
    the env frame) at episode step ``steps[i, j]``, for j < ``counts[i]``. Steps
    must be non-decreasing (equal steps = a volley, thrown together); throws at
    step 0 happen at reset. Takes effect at the next reset."""
    dev = self.active.device
    self.schedule = (steps.to(dev).long(), starts.to(dev).float(), counts.to(dev).long())

  def _replay(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, step) -> None:
    steps, starts, counts = self.schedule
    # Each pass throws at most one fruit per env; a volley (several throws on
    # the same step) takes several passes. Stop when nothing is due. Bounded by
    # the slot count (+1 to notice that nothing more is due): beyond that the
    # spawns would be skipped for lack of a free slot anyway.
    for _ in range(len(self.names) + 1):
      ptr = self.schedule_ptr[env_ids]
      has_next = ptr < counts[env_ids]
      ptr_c = ptr.clamp(max=steps.shape[1] - 1)
      now = step if isinstance(step, int) else step[env_ids]
      due = has_next & (steps[env_ids, ptr_c] <= now)
      if not due.any():
        return
      ids = env_ids[due]
      self.spawn(env, ids, start=starts[ids, ptr_c[due]])
      self.schedule_ptr[ids] += 1

  # State access.

  def positions(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """(envs, slots, 3) world-frame centers of the bodies in play (garbage for
    free slots: mask with ``active``)."""
    return self._live(env, "root_link_pos_w")

  def velocities(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    return self._live(env, "root_link_lin_vel_w")

  def _live(self, env: ManagerBasedRlEnv, field: str) -> torch.Tensor:
    whole = torch.stack([getattr(env.scene[n].data, field) for n in self.names], 1)
    cut = torch.stack([getattr(env.scene[n].data, field) for n in self.sliced_names], 1)
    return torch.where(self.sliced[..., None], cut, whole)

  # Spawning.

  def spawn(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, start: torch.Tensor | None = None
  ) -> None:
    """Drop one new fruit in each of ``env_ids``, using each env's first free slot.
    Each fruit draws its own trajectory type, then a start state from that range,
    unless ``start`` (len(env_ids), 6) gives the start states.

    Envs with every slot busy (already ``len(names)`` fruit in the air) skip
    this spawn, which caps the number of simultaneous fruit.
    """
    free = ~self.active[env_ids]
    has_free = free.any(1)
    self.skipped_count[env_ids[~has_free]] += 1
    env_ids = env_ids[has_free]
    free = free[has_free]
    n = len(env_ids)
    if n == 0:
      return
    slot = free.to(torch.int8).argmax(1)  # first free slot

    if start is None:
      kind = torch.multinomial(self.drop_weights, n, replacement=True)
      lo, hi = self.drop_bounds[kind].unbind(-1)  # (n, 6) each
      start = lo + (hi - lo) * torch.rand_like(lo)
    else:
      start = start[has_free]
    pos = start[:, :3] + env.scene.env_origins[env_ids]
    state = torch.zeros(n, 13, device=env.device)
    state[:, 0:3] = pos
    state[:, 3] = 1.0  # identity quaternion (w, x, y, z)
    state[:, 7:10] = start[:, 3:]

    for k, name in enumerate(self.names):
      sel = (slot == k).nonzero().squeeze(-1)
      if sel.numel() == 0:
        continue
      ids = env_ids[sel]
      env.scene[name].write_root_state_to_sim(state[sel], ids)
      self.active[ids, k] = True
      self.sliced[ids, k] = False
      self.prev_fruit_pos[ids, k] = pos[sel]
      self.age_steps[ids, k] = 0
    self.spawned_count[env_ids] += 1

  # Per-step bookkeeping: cut detection, landing, swapping cut fruit to their
  # green twins. Idempotent within a
  # step, so every reward/metric can call it and the first caller does the work.

  def update(self, env: ManagerBasedRlEnv) -> None:
    if self._updated_at == env.common_step_counter:
      return
    self._updated_at = env.common_step_counter

    # One more control step has passed for every fruit in the air. (Spawns run
    # after this in env.step, so a fruit is 1 step old at its first update.)
    self.age_steps += self.active.long()

    pos = self.positions(env)
    vel = self.velocities(env)
    robot = env.scene[self.ee_cfg.name]
    blade = robot.data.site_pos_w[:, self.ee_cfg.site_ids].squeeze(1)

    # Shaping targets: every fruit still in the air and unsliced.
    candidate = self.active & ~self.sliced
    self.shaping_mask = candidate.float()
    self.shaping_pos = pos
    self.shaping_vel = vel

    # Cuts, for all slots at once. Blade is (envs, 1, 3), fruit (envs, slots, 3).
    radius = self.fruit_radius(env)[:, None]
    cut, _, speed = slicing.check_slice(
      self.prev_blade_pos[:, None],
      blade[:, None],
      self.prev_fruit_pos,
      pos,
      dt=env.step_dt,
      hit_radius=radius,
      min_blade_speed=self._param(env, "min_blade_speed", self.min_blade_speed)[:, None],
    )
    self.blade_speed = torch.where(self.has_prev, speed[:, 0], torch.zeros_like(speed[:, 0]))
    hit = cut & candidate & self.has_prev[:, None]
    self.new_slices = hit.sum(1).float()
    self.sliced_count += hit.sum(1)
    # Time to intercept, at control-step resolution (the cut happened somewhere
    # within the last step).
    self.new_hits = hit
    self.new_intercept_times = torch.where(
      hit, self.age_steps.float() * env.step_dt, torch.zeros_like(pos[..., 0])
    )
    self.intercept_time_sum += self.new_intercept_times.sum(1)

    # Fruit that reached the floor (sliced or not) free their slot.
    floor = env.scene.env_origins[:, 2:3]
    landed = self.active & (pos[..., 2] - floor <= radius)
    missed = landed & ~self.sliced & ~hit
    self.new_misses = missed.sum(1).float()
    self.missed_count += missed.sum(1)
    self.active &= ~landed

    self.prev_fruit_pos = pos.clone()
    self.prev_blade_pos = blade.clone()
    self.has_prev[:] = True

    # Hand freshly cut fruit to their green twins, then clear the landed ones.
    # (Both need the ids on the host, so only do the work when there is any.)
    if hit.any():
      for k in range(len(self.names)):
        ids = hit[:, k].nonzero().squeeze(-1)
        if ids.numel() > 0:
          self._swap_to_sliced(env, k, ids, pos[ids, k], vel[ids, k])
    self.sliced |= hit
    if landed.any():
      for k in range(len(self.names)):
        ids = landed[:, k].nonzero().squeeze(-1)
        if ids.numel() > 0:
          self._park(env, k, ids)

  # Delayed view of the fruit, for the observation.

  def observed_fruit(
    self, env: ManagerBasedRlEnv, lag: torch.Tensor | None
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """World positions (envs, slots, 3), velocities and "unsliced in the air" flags
    (envs, slots) of the fruit as they were ``lag`` (envs,) policy steps ago.

    With no lag, or lag 0, this is the current state. Right after a reset, when
    there is less history than the lag, the oldest available frame is used.
    """
    pos = self.positions(env)
    vel = self.velocities(env)
    cand = self.active & ~self.sliced
    if lag is None:
      return pos, vel, cand
    # One new frame per policy step; a second call within a step refreshes it.
    if self._observed_at != env.common_step_counter:
      self._observed_at = env.common_step_counter
      self.hist_pos = self.hist_pos.roll(1, dims=1)
      self.hist_vel = self.hist_vel.roll(1, dims=1)
      self.hist_candidate = self.hist_candidate.roll(1, dims=1)
      self.hist_len = (self.hist_len + 1).clamp(max=HISTORY)
    self.hist_pos[:, 0] = pos
    self.hist_vel[:, 0] = vel
    self.hist_candidate[:, 0] = cand
    self.hist_len.clamp_(min=1)
    i = torch.minimum(lag.clamp(0, HISTORY - 1), self.hist_len - 1)
    e = torch.arange(env.num_envs, device=env.device)
    return self.hist_pos[e, i], self.hist_vel[e, i], self.hist_candidate[e, i]

  # Internals.

  def _swap_to_sliced(self, env, k: int, ids, pos, vel) -> None:
    """Continue fruit ``k``'s fall in its green twin and park the red body."""
    state = torch.zeros(len(ids), 13, device=env.device)
    # Positions read after a physics step lag the true position by one physics
    # substep; carry that over so the fruit does not jump back.
    state[:, 0:3] = pos + vel * env.physics_dt
    state[:, 3] = 1.0
    state[:, 7:10] = vel
    env.scene[self.sliced_names[k]].write_root_state_to_sim(state, ids)
    self._park_one(env, self.names[k], ids)

  def _park(self, env, k: int, env_ids: torch.Tensor) -> None:
    """Hide both bodies of slot ``k`` in ``env_ids``: under the floor, at rest."""
    self._park_one(env, self.names[k], env_ids)
    self._park_one(env, self.sliced_names[k], env_ids)

  def _park_one(self, env, name: str, env_ids: torch.Tensor) -> None:
    state = torch.zeros(len(env_ids), 13, device=env.device)
    state[:, 0:3] = env.scene.env_origins[env_ids]
    state[:, 2] += PARK_HEIGHT
    state[:, 3] = 1.0
    env.scene[name].write_root_state_to_sim(state, env_ids)


def get_fruit_pool(env: ManagerBasedRlEnv, update: bool = False) -> FruitPool:
  """The env's FruitPool. With ``update=True``, first run this step's bookkeeping
  (use it from rewards/metrics; observations just read the current state)."""
  pool = env.event_manager.get_term_cfg(POOL_TERM_NAME).func
  if update:
    pool.update(env)
  return pool


def spawn_fruit(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Per-step event: drop the next fruit in each env whose gap ran out (or whose
  next scheduled throw is due, in replay mode)."""
  get_fruit_pool(env).tick(env)
