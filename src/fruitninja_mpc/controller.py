"""Finite-horizon joint tracking for MuJoCo-validated interception legs."""

import numpy as np

from fruitninja_intercept.planner import InterceptPlanner


class MPCPlanner(InterceptPlanner):
  """Use finite-horizon tracking on the leg selected by the task search.

  In joint acceleration coordinates, perturbations about the cubic reference
  follow a discrete double integrator. The quadratic tracking problem is
  identical for each joint. Cache its first-move Riccati gain for every horizon
  length, and recompute the first move from the measured tracking error each tick.
  """

  horizon_steps = 12

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    dt = self.cfg.dt
    transition = np.array([[1.0, dt], [0.0, 1.0]])
    control = np.array([0.5 * dt**2, dt])
    state_cost = np.diag([80.0, 1.0])
    acceleration_cost = 0.08
    cost_to_go = np.diag([400.0, 6.0])
    gains = [np.zeros(2)]
    for _ in range(self.horizon_steps):
      gain = (control @ cost_to_go @ transition
              / (acceleration_cost + control @ cost_to_go @ control))
      gains.append(gain)
      cost_to_go = (state_cost + transition.T @ cost_to_go @ transition
                    - np.outer(transition.T @ cost_to_go @ control, gain))
    self.gains = tuple(gains)

  def track(self, seg, t, q, v):
    """Apply the first MPC move with PD target and actuator effort bounds."""
    dt = self.cfg.dt
    steps = min(self.horizon_steps, max(1, round((seg.t1 - t) / dt)))
    reference_q, reference_v, _ = seg.sample(t)
    q_mid, v_mid, acceleration = seg.sample(t + 0.5 * dt)
    return seg, self._track_samples(q, v, self.gains[steps], reference_q, reference_v,
                                    q_mid, v_mid, acceleration)

  def rollout_commands(self, seg, steps):
    """Prepare immutable reference samples once for a validation rollout."""
    dt = self.cfg.dt
    times = seg.t0 + np.arange(steps) * dt
    reference_q, reference_v, _ = seg.sample(times)
    q_mid, v_mid, acceleration = seg.sample(times + 0.5 * dt)
    gains = [self.gains[min(self.horizon_steps, max(1, round((seg.t1 - t) / dt)))]
             for t in times]
    samples = tuple(zip(gains, reference_q, reference_v, q_mid, v_mid, acceleration, strict=True))
    return lambda index, q, v: self._track_samples(q, v, *samples[index])

  def _track_samples(self, q, v, gains, reference_q, reference_v, q_mid, v_mid, acceleration):
    kp, kd = gains
    correction = kp * (reference_q - q) + kd * (reference_v - v)
    acceleration = acceleration + correction
    act = self.act
    torque = self.kin.id(q_mid, v_mid, acceleration) + act.armature * acceleration
    target = q_mid + (torque + act.kd * v_mid) / act.kp
    lower = q + (act.kd * v - act.effort) / act.kp
    upper = q + (act.kd * v + act.effort) / act.kp
    target = np.clip(np.clip(target, lower, upper), act.q_lo, act.q_hi)
    return target
