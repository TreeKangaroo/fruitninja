"""Cubic Hermite intercepts with weighted IK and held PD feedforward."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

import numpy as np

from fruitninja_common import slicing
from fruitninja_intercept.model import GRAVITY, NJ, ActuatorModel, IiwaModel


@dataclass
class FastConfig:
  dt: float = 0.02  # control period
  physics_dt: float = 0.005
  min_speed: float = slicing.MIN_BLADE_SPEED
  hit_radius: float = slicing.HIT_RADIUS
  speed_gain: float = 1.4  # aim at this multiple of the cut's speed threshold
  ik_tol: float = 2e-3  # [m] blade-to-aim-point error accepted from IK
  vel_frac: float = 1.0  # fraction of the joint velocity limits a leg may use
  torque_frac: float = 0.95
  limit_margin: float = 0.0  # [rad] kept from the soft joint limits
  margin_cap: float = 0.95  # take the earliest arrival whose worst limit ratio is below this
  min_leg_s: float = 0.05
  z_floor: float = 0.12  # do not aim below this height [m]
  max_leg_s: float = 0.7
  exhaustive: bool = False


class Kin:
  """Kinematics/dynamics callables, from the numeric model or from CasADi functions."""

  def __init__(self, model: IiwaModel, act: ActuatorModel, fns: dict | None = None):
    self.model, self.act = model, act
    if fns is None:
      # self.ee, self.jac, self.id = model.ee_pos_num, model.ee_jacobian_num, model.inverse_dynamics
      # self.id_samples = lambda q, v, a: np.stack([
      #   self.id(x, y, z) for x, y, z in zip(q, v, a, strict=True)
      # ])
      raise ValueError("Kin requires CasADi functions for speed; use fns dict")
    else:
      ee, jac, idf = fns["ee_pos"], fns["ee_jacobian"], fns["inverse_dynamics"]
      self.ee = lambda q: np.asarray(ee(q)).ravel()
      self.jac = lambda q: np.asarray(jac(q))
      self.id = lambda q, v, a: np.asarray(idf(q, v, a)).ravel()
      mapped = idf.map(5)
      self.id_samples = lambda q, v, a: np.asarray(mapped(q.T, v.T, a.T)).T
      self.pose_jac = lambda q: (self.ee(q), self.jac(q))

  def use_generated(self, functions):
    self.pose_jac = functions["blade_pose_jac"]
    self.id = functions["arm_torque"]
    batch = functions["arm_torque_batch"]
    self.id_samples = lambda q, v, a: batch(q.T, v.T, a.T).T


@dataclass
class FruitBallistic:
  """A fruit's future path from an observation at absolute time ``t_obs``."""

  p: np.ndarray  # true position at t_obs
  v: np.ndarray
  t_obs: float
  physics_dt: float = 0.005

  @classmethod
  def from_observation(cls, p_obs, v_obs, t_obs, physics_dt=0.005):
    # The viewer snapshots the forwarded simulation state at the control boundary.
    return cls(np.asarray(p_obs, float), np.asarray(v_obs, float), float(t_obs), physics_dt)

  def pos(self, t):
    elapsed = t - self.t_obs
    gravity = np.array([0.0, 0.0, -GRAVITY])
    return self.p + (self.v + 0.5 * gravity * (elapsed + self.physics_dt)) * elapsed

  def landing_time(self, z: float) -> float:
    speed = self.v[2] - 0.5 * GRAVITY * self.physics_dt
    discriminant = speed**2 + 2 * GRAVITY * (self.p[2] - z)
    if discriminant < 0:
      return self.t_obs
    return self.t_obs + max(0.0, (speed + np.sqrt(discriminant)) / GRAVITY)


@dataclass(frozen=True)
class Segment:
  """Cubic Hermite joint trajectory q(t) on [t0, t0 + T]."""

  t0: float
  T: float
  q0: np.ndarray
  v0: np.ndarray
  qg: np.ndarray
  vg: np.ndarray

  @property
  def t1(self):
    return self.t0 + self.T

  def coefficients(self):
    delta = self.qg - self.q0
    b = self.T * self.v0
    c = 3 * delta - self.T * (2 * self.v0 + self.vg)
    d = -2 * delta + self.T * (self.v0 + self.vg)
    return b, c, d

  def sample(self, t):
    s = np.clip((np.asarray(t) - self.t0) / self.T, 0.0, 1.0)[..., None]
    b, c, d = self.coefficients()
    return (self.q0 + s * (b + s * (c + s * d)),
            (b + s * (2 * c + s * 3 * d)) / self.T,
            (2 * c + s * 6 * d) / self.T**2)

  def extrema(self):
    """Evaluate each joint at its exact position and velocity extrema."""
    b, c, d = self.coefficients()
    a = 3 * d
    k = 2 * c
    discriminant = k * k - 4 * a * b
    quadratic = (np.abs(a) > 1e-12) & (discriminant >= 0)
    root = np.sqrt(np.maximum(0, discriminant))
    # Stable quadratic formula, with a linear fallback for degenerate cubics.
    numerator = -0.5 * (k + np.copysign(root, k))
    linear = np.divide(-b, k, out=np.zeros_like(b), where=np.abs(k) > 1e-12)
    r1 = np.divide(numerator, a, out=linear, where=quadratic)
    r2 = np.divide(b, numerator, out=np.zeros_like(b),
                   where=quadratic & (np.abs(numerator) > 1e-12))
    pv = np.clip(np.stack((r1, r2)), 0, 1)
    positions = self.q0 + pv * (b + pv * (c + pv * d))
    s = np.clip(np.divide(-c, a, out=np.zeros_like(c), where=np.abs(a) > 1e-12), 0, 1)
    velocity = (b + s * (k + s * a)) / self.T
    return np.vstack((self.q0, self.qg, positions)), np.vstack((self.v0, self.vg, velocity))

  def reanchored(self, t_now, q, v):
    """Same goal, new start (closed-loop replanning from the measured state)."""
    return Segment(t_now, self.t1 - t_now, np.array(q, float), np.array(v, float), self.qg, self.vg)


@dataclass(frozen=True)
class Leg:
  segment: Segment
  target: object  # fruit identity when supplied by the task planner
  margin: float
  terminal: tuple[np.ndarray, np.ndarray] | None = None

  @property
  def goal_state(self):
    q, v = self.terminal or (self.segment.qg, self.segment.vg)
    return q, v, self.segment.t1


class InterceptPlanner:
  def __init__(self, model: IiwaModel, act: ActuatorModel, cfg: FastConfig | None = None,
               fns: dict | None = None, home: np.ndarray | None = None):
    self.cfg = cfg or FastConfig()
    self.kin = Kin(model, act, fns)
    self.act = act
    self.W = act.vel_limit
    self.home = home
    self.reach = sum(np.linalg.norm(link.pos) for link in model.links[2:]) + np.linalg.norm(model.ee_pos)
    self.s_torque = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

  # ---- inverse kinematics: velocity-limit-weighted, nullspace pulled to q_ref ----------
  def ik(self, target, q_init, q_ref, iters=14, lam=0.02, null_gain=0.35):
    kin, act = self.kin, self.act
    W2 = self.W**2
    damping = lam**2 * np.eye(3)
    identity = np.eye(NJ)
    q = np.clip(q_init, act.q_lo, act.q_hi)
    for _ in range(iters):
      position, J = kin.pose_jac(q)
      e = target - position
      weighted = J * W2
      A = weighted @ J.T + damping
      Jp = np.linalg.solve(A, weighted).T
      dq = Jp @ e + (identity - Jp @ J) @ (null_gain * (q_ref - q))
      big = np.max(np.abs(dq)) / 0.25
      if big > 1.0:
        dq = dq / big
      q = np.clip(q + dq, act.q_lo, act.q_hi)
      if np.linalg.norm(e) < 0.3 * self.cfg.ik_tol and np.max(np.abs(dq)) < 2e-3:
        break
    return q, float(np.linalg.norm(target - kin.ee(q)))

  # ---- leg evaluation ----------------------------------------------------------------
  def margin(self, seg: Segment) -> float:
    """Worst ratio of the leg to its limits; <= 1 is feasible (inf if a joint limit is hit)."""
    cfg, act = self.cfg, self.act
    qs, vs = seg.extrema()
    if np.any(qs < act.q_lo + cfg.limit_margin) or np.any(qs > act.q_hi - cfg.limit_margin):
      return np.inf
    m_v = float(np.max(np.abs(vs) / (act.vel_limit * cfg.vel_frac)))
    if m_v > 1.0:  # no point computing torques
      return m_v
    q, v, a = seg.sample(seg.t0 + self.s_torque * seg.T)
    tau = self.kin.id_samples(q, v, a) + act.armature * a
    return max(m_v, float(np.max(np.abs(tau) / (act.effort * cfg.torque_frac))))


  def goal_velocities(self, q_goal, q0):
    """Terminal joint velocities that give the blade ``speed_gain * min_speed`` (any direction
    the arm can afford): top singular directions of J*W and the direction of travel."""
    cfg = self.cfg
    spd = cfg.speed_gain * cfg.min_speed
    J = self.kin.jac(q_goal)
    _, S, Vt = np.linalg.svd(J * self.W)
    out = []
    for i in range(3):
      if S[i] < 1e-3:
        continue
      vg = self.W * Vt[i] * (spd / S[i])
      out += [vg, -vg]
    dq = q_goal - q0
    s = np.linalg.norm(J @ dq)
    if s > 1e-3:
      out.append(dq * (spd / s))
    return out

  # ---- one leg to one fruit -------------------------------------------------------------
  def plan_leg(self, q0, v0, t0, fruit, step_lo, step_hi, validate, *,
               target=None, deadline=float("inf"), stats=None):
    """Search coarse arrival ticks first and validate the strongest connections."""
    cfg = self.cfg
    lo = max(step_lo, int(np.ceil((t0 + cfg.min_leg_s) / cfg.dt - 1e-9)))
    hi = min(step_hi, int(np.floor((t0 + cfg.max_leg_s) / cfg.dt)))
    times = range(lo, hi + 1)
    best = None
    seed = q0
    for tick in (*times[::3], *(tick for tick in times if (tick - lo) % 3)):
      if time.perf_counter() >= deadline:
        break
      end = tick * cfg.dt
      # The task scores the pair of derived poses one physics substep before
      # the command boundary. Aim slightly through the end of that sweep.
      p = fruit.pos(end - cfg.physics_dt)
      if p[2] < cfg.z_floor or np.linalg.norm(p - self.kin.model.shoulder) > self.reach:
        continue
      postures = [seed]
      if self.home is not None and np.max(np.abs(seed - self.home)) > 0.15:
        postures.append(self.home)
      candidates = []
      for initial in postures:
        goal, error = self.ik(p, initial, q0)
        if error > cfg.ik_tol:
          continue
        seed = goal
        if stats is not None:
          stats["ik"] += 1
        for velocity in self.goal_velocities(goal, q0):
          seg = Segment(t0, end - t0, q0, v0, goal, velocity)
          margin = self.margin(seg)
          if margin <= 1:
            candidates.append(Leg(seg, target, margin))
      ranked = sorted(candidates, key=lambda leg: leg.margin)
      for candidate in ranked if cfg.exhaustive else ranked[:2]:
        if stats is not None:
          stats["screened"] += 1
        terminal = validate(candidate, fruit, deadline)
        if terminal is None:
          continue
        choice = replace(candidate, terminal=terminal)
        if best is None or (choice.margin, end) < (best.margin, best.segment.t1):
          best = choice
        if not cfg.exhaustive and choice.margin <= cfg.margin_cap:
          return choice
        break
    return best

  def plan_reposition(self, q, v, t, stop_tick, validate, deadline):
    """Find a verified move from the idle state to the nominal ready pose."""
    dt = self.cfg.dt
    available = stop_tick - round(t / dt)
    for duration in (0.24, 0.36, 0.50, 0.66):
      steps = round(duration / dt)
      if steps > available or time.perf_counter() >= deadline:
        break
      seg = Segment(t, steps * dt, q, v, self.home, np.zeros_like(v))
      margin = self.margin(seg)
      if margin <= 1:
        leg = Leg(seg, None, margin)
        terminal = validate(leg, None, deadline)
        if terminal is not None:
          return replace(leg, terminal=terminal)
    return None

  # ---- targets ----------------------------------------------------------------------
  def command(self, seg: Segment, t_from: float) -> np.ndarray:
    """PD position target to hold for one control step starting at ``t_from``: feedforward
    evaluated at the middle of the step (the average of the ramp over the hold)."""
    act = self.act
    q, v, a = seg.sample(t_from + 0.5 * self.cfg.dt)
    tau = self.kin.id(q, v, a) + act.armature * a
    return np.clip(q + (tau + act.kd * v) / act.kp, act.q_lo, act.q_hi)

  def track(self, seg, t, q, v):
    """Re-anchor only when the replacement keeps the original endpoint and limits."""
    if seg.t1 - t >= 3 * self.cfg.dt:
      qr, vr, _ = seg.sample(t)
      if np.max(np.abs(q - qr)) > 0.012 or np.max(np.abs(v - vr)) > 0.12:
        anchored = seg.reanchored(t, q, v)
        if self.margin(anchored) <= 1.0:
          seg = anchored
    return seg, self.command(seg, t)

  def hold(self, q):
    zero = np.zeros_like(q)
    return np.clip(q + self.kin.id(q, zero, zero) / self.act.kp,
                   self.act.q_lo, self.act.q_hi)
