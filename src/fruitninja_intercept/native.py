"""Native MuJoCo arm and independent held-command rollout."""

import time

import mujoco
import numpy as np

from fruitninja_common import robot, slicing
from fruitninja_common.fruit import FRUIT_RADIUS
from fruitninja_intercept.model import GRAVITY


class NativeArm:
  def __init__(self, dt=0.02, physics_dt=0.005, fruit_slots=0, fast_validation=False):
    self.dt = dt
    self.fast_validation = fast_validation
    self.substeps = round(dt / physics_dt)
    if self.substeps < 1 or not np.isclose(self.substeps * physics_dt, dt):
      raise ValueError("Control period must be a multiple of the physics timestep")
    spec = robot.get_iiwa_spec()
    spec.option.timestep = physics_dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(5, 5, 0.1))
    for name in robot.JOINT_NAMES:
      joint = spec.joint(name)
      joint.armature = robot.ARMATURE[name]
      limit = robot.EFFORT_LIMITS[name]
      actuator = spec.add_actuator(
        name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
        forcelimited=True, forcerange=(-limit, limit),
      )
      actuator.set_to_position(kp=robot.STIFFNESS[name], kv=robot.DAMPING[name])
    for i in range(fruit_slots):
      body = spec.worldbody.add_body(name=f"fruit_display_{i}", mocap=True, pos=(0, 0, -5))
      body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(FRUIT_RADIUS, 0, 0),
                    contype=0, conaffinity=0, rgba=(0.9, 0.2, 0.1, 1.0))
    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)
    self.blade = self.model.site(robot.EE_SITE_NAME).id

  def reset(self, q, v):
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[:] = q
    self.data.qvel[:] = v
    self.data.ctrl[:] = q
    mujoco.mj_forward(self.model, self.data)

  def step(self, action):
    self.data.ctrl[:] = action
    mujoco.mj_step(self.model, self.data, nstep=self.substeps)
    return self.data.site_xpos[self.blade].copy()


  def validate(self, planner, leg, fruit, deadline):
    """Roll out the same feedback and zero-order hold used at runtime."""
    if self.fast_validation and hasattr(planner, "rollout_commands"):
      return self._validate_prepared(planner, leg, fruit, deadline)
    seg = leg.segment
    model, data = self.model, self.data
    h = model.opt.timestep
    act = planner.act
    self.reset(seg.q0, seg.v0)
    before = after = data.site_xpos[self.blade].copy()
    steps = round(seg.T / self.dt)
    hit = fruit is None
    for k in range(steps):
      if time.perf_counter() >= deadline:
        return None
      t = leg.segment.t0 + k * self.dt
      before = after
      seg, u = planner.track(seg, t, data.qpos.copy(), data.qvel.copy())
      data.ctrl[:] = u
      for _ in range(self.substeps):
        tau = act.pd_torque(data.qpos, data.qvel, u)
        if np.any(np.abs(tau) > act.effort + 1e-3):
          return None
        mujoco.mj_step(model, data)
        if (data.ncon or not np.all(np.isfinite(data.qpos))
            or np.any(data.qpos < act.q_lo - 1e-3) or np.any(data.qpos > act.q_hi + 1e-3)
            or not np.all(np.abs(data.qvel) <= act.vel_limit + 1e-3)):
          return None
      after = data.site_xpos[self.blade].copy()
      if fruit is not None and k == steps - 1:
        sliced, _, _ = slicing.check_slice(
          before, after, fruit.pos(t - h), fruit.pos(t + self.dt - h),
          self.dt, planner.cfg.hit_radius, planner.cfg.min_speed,
        )
        hit |= bool(sliced)
    mujoco.mj_forward(model, data)
    if not hit or data.ncon:
      return None
    if fruit is None and np.max(np.abs(data.qvel)) > 0.15:
      return None
    return data.qpos.copy(), data.qvel.copy()

  def _validate_prepared(self, planner, leg, fruit, deadline):
    seg = leg.segment
    model, data = self.model, self.data
    act, dt = planner.act, self.dt
    steps = round(seg.T / dt)
    if steps < 1 or time.perf_counter() >= deadline:
      return None
    command = planner.rollout_commands(seg, steps)
    q_min, q_max = act.q_lo - 1e-3, act.q_hi + 1e-3
    velocity_limit, effort_limit = act.vel_limit + 1e-3, act.effort + 1e-3
    if fruit is not None:
      last = seg.t0 + (steps - 1) * dt
      h = model.opt.timestep
      fruit_before, fruit_after = fruit.pos(last - h), fruit.pos(last + dt - h)
    self.reset(seg.q0, seg.v0)
    q, v = data.qpos, data.qvel
    for index in range(steps):
      if time.perf_counter() >= deadline:
        return None
      if fruit is not None and index == steps - 1:
        blade_before = data.site_xpos[self.blade].copy()
      u = command(index, q, v)
      data.ctrl[:] = u
      for _ in range(self.substeps):
        if np.any(np.abs(act.pd_torque(q, v, u)) > effort_limit):
          return None
        mujoco.mj_step(model, data)
        if (data.ncon or not np.all(np.isfinite(q))
            or np.any(q < q_min) or np.any(q > q_max)
            or not np.all(np.abs(v) <= velocity_limit)):
          return None
    if fruit is not None:
      hit, _, _ = slicing.check_slice(
        blade_before, data.site_xpos[self.blade], fruit_before, fruit_after, dt,
        planner.cfg.hit_radius, planner.cfg.min_speed,
      )
      if not hit:
        return None
    mujoco.mj_forward(model, data)
    if data.ncon or (fruit is None and np.max(np.abs(v)) > 0.15):
      return None
    return q.copy(), v.copy()
