"""Domain randomization: per-env physical, timing and latency parameters.

Every randomized quantity is one *factor* in ``FACTORS``, and every factor
belongs to a *group* in ``GROUPS``. A group is switched on for training with a
CLI flag, e.g.

  --env.events.domain-rand.params.latency True

and is held at its nominal value when off. With every group off (the default)
the task is exactly the unrandomized one.

The same ``FACTORS`` ranges are used to generate the held-out test set
(scripts/make_test_set.py), so a policy trained with a group on has seen the
test range of that group, and one trained with it off has not.

Two modes:
  * train (default): each reset draws new values for the reset envs.
  * fixed: ``set_fixed`` pins every env to given values (one test-set setting
    per env) and resets no longer resample. Used by scripts/eval_test_set.py.

Who reads what:
  * this class writes the robot model fields (dynamics group) itself;
  * ``FruitPool`` reads ``fruit_radius``, ``min_blade_speed`` and ``gap_scale``;
  * the ``upcoming_fruit`` observation reads ``obs_lag``;
  * ``DelayedDifferentialIKAction`` reads ``act_lag`` and ``hold_prob``.

Factors that cannot matter in this simulator are deliberately absent: fruit
mass and friction (the fruit never collides; the cut is geometric) and
lighting / camera pose (the policy observes state, not images).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from fruitninja_common import blade, slicing
from fruitninja_common.fruit import FRUIT_RADIUS
from fruitninja_common.robot import EFFORT_LIMITS
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

__all__ = [
  "FACTORS",
  "GROUPS",
  "MAX_LAG",
  "DomainRand",
  "Factor",
  "find_domain_rand",
  "get_domain_rand",
  "nominal_values",
]

DR_TERM_NAME = "domain_rand"


@dataclass(frozen=True)
class Factor:
  group: str
  nominal: float
  lo: float
  hi: float
  integer: bool = False  # sampled uniformly from {lo, ..., hi}
  doc: str = ""


GROUPS: tuple[str, ...] = ("latency", "dynamics", "fruit_size", "timing", "blade_speed")

FACTORS: dict[str, Factor] = {
  # Latency. One policy step = 20 ms.
  "obs_lag": Factor("latency", 0, 0, 4, integer=True,
                    doc="policy steps the fruit observation is out of date"),
  "act_lag": Factor("latency", 0, 0, 2, integer=True,
                    doc="policy steps before a command takes effect"),
  "hold_prob": Factor("latency", 0.0, 0.0, 0.2,
                      doc="chance per step that the controller misses the new command "
                          "(control-rate jitter) and keeps the previous target"),
  # Robot dynamics.
  "joint_friction": Factor("dynamics", 0.0, 0.0, 0.03,
                           doc="joint friction loss as a fraction of each joint's "
                               "effort limit (0.03 = 9.6 N m on joint1)"),
  "armature_scale": Factor("dynamics", 1.0, 0.8, 1.2, doc="x reflected rotor inertia"),
  "link_mass_scale": Factor("dynamics", 1.0, 0.8, 1.2,
                            doc="x mass and inertia of link1-link7"),
  "blade_mass_scale": Factor("dynamics", 1.0, 0.5, 1.5,
                             doc="x mass and inertia of the blade"),
  "kp_scale": Factor("dynamics", 1.0, 0.8, 1.2, doc="x PD stiffness"),
  "kd_scale": Factor("dynamics", 1.0, 0.8, 1.2, doc="x PD damping"),
  # Fruit.
  "fruit_radius": Factor("fruit_size", FRUIT_RADIUS, 0.03, 0.05,
                         doc="[m] fruit radius = hit radius (observed by the policy)"),
  # Throw timing.
  "gap_scale": Factor("timing", 1.0, 0.5, 1.5,
                      doc="x the gap between consecutive throws (SPAWN_INTERVAL_S)"),
  # Task.
  "min_blade_speed": Factor("blade_speed", slicing.MIN_BLADE_SPEED, 0.4, 0.8,
                            doc="[m/s] blade speed needed for a cut"),
}

# Ring-buffer depth for the observation and action delays: the largest lag any
# test suite uses (scripts/eval_test_set.py goes up to 4) plus headroom.
MAX_LAG = 8


def nominal_values() -> dict[str, float]:
  return {name: f.nominal for name, f in FACTORS.items()}


@requires_model_fields(
  "dof_frictionloss",
  "dof_armature",
  "body_mass",
  "body_inertia",
  "actuator_gainprm",
  "actuator_biasprm",
  recompute=RecomputeLevel.set_const,
)
class DomainRand:
  """Reset event that owns every env's randomized parameters (see module doc)."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    p = cfg.params
    unknown = set(p) - set(GROUPS) - {"asset_cfg"}
    if unknown:
      raise ValueError(f"domain_rand: unknown params {sorted(unknown)}; groups are {GROUPS}")
    self.enabled = {g: bool(p.get(g, False)) for g in GROUPS}
    self.fixed = False
    n, dev = env.num_envs, env.device
    self.values: dict[str, torch.Tensor] = {
      name: torch.full((n,), f.nominal, device=dev,
                       dtype=torch.long if f.integer else torch.float)
      for name, f in FACTORS.items()
    }

    robot: Entity = env.scene[p["asset_cfg"].name]
    idx = robot.indexing
    # Joints in the robot's own order, with their friction scale (effort limit).
    self.dof_adr = idx.joint_v_adr.long()
    self.friction_per_unit = torch.tensor(
      [EFFORT_LIMITS[name] for name in robot.joint_names], device=dev
    )
    link_ids, _ = robot.find_bodies(r"link[1-7]")
    blade_ids, _ = robot.find_bodies(blade.BLADE_BODY_NAME)
    self.link_body = idx.body_ids[torch.tensor(link_ids, device=dev)].long()
    self.blade_body = idx.body_ids[torch.tensor(blade_ids, device=dev)].long()
    self.ctrl = idx.ctrl_ids.long()

  # Reset event.

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, **_) -> None:
    if not self.fixed:
      self._sample(env_ids)
    self._write_model(env, env_ids)

  def set_fixed(self, env: ManagerBasedRlEnv, values: dict[str, torch.Tensor]) -> None:
    """Pin every env to ``values`` (factor name -> (num_envs,) tensor; missing
    factors are nominal). Resets keep these values from now on."""
    unknown = set(values) - set(FACTORS)
    if unknown:
      raise ValueError(f"unknown factors {sorted(unknown)}")
    for name, f in FACTORS.items():
      v = values.get(name)
      if v is None:
        self.values[name].fill_(f.nominal)
      else:
        self.values[name][:] = torch.as_tensor(v, device=self.values[name].device).to(
          self.values[name].dtype
        )
    self.fixed = True
    ids = torch.arange(env.num_envs, device=env.device)
    self._write_model(env, ids)
    env.sim.recompute_constants(RecomputeLevel.set_const)

  # Internals.

  def _sample(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    for name, f in FACTORS.items():
      out = self.values[name]
      if not self.enabled[f.group]:
        out[env_ids] = f.nominal
      elif f.integer:
        out[env_ids] = torch.randint(int(f.lo), int(f.hi) + 1, (n,), device=out.device)
      else:
        out[env_ids] = f.lo + (f.hi - f.lo) * torch.rand(n, device=out.device)

  def _write_model(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
    m = env.sim.model
    v = self.values
    e = env_ids.long()[:, None]
    default = env.sim.get_default_field

    m.dof_frictionloss[e, self.dof_adr] = (
      v["joint_friction"][env_ids, None] * self.friction_per_unit
    )
    m.dof_armature[e, self.dof_adr] = (
      default("dof_armature")[self.dof_adr] * v["armature_scale"][env_ids, None]
    )
    # Uniform density change: mass and inertia scale together, COM unchanged.
    for body, key in ((self.link_body, "link_mass_scale"), (self.blade_body, "blade_mass_scale")):
      s = v[key][env_ids, None]
      m.body_mass[e, body] = default("body_mass")[body] * s
      m.body_inertia[e, body] = default("body_inertia")[body] * s[..., None]
    # Position actuators: force = kp * ctrl - kp * q - kd * qdot.
    kp = v["kp_scale"][env_ids, None]
    kd = v["kd_scale"][env_ids, None]
    m.actuator_gainprm[e, self.ctrl, 0] = default("actuator_gainprm")[self.ctrl, 0] * kp
    m.actuator_biasprm[e, self.ctrl, 1] = default("actuator_biasprm")[self.ctrl, 1] * kp
    m.actuator_biasprm[e, self.ctrl, 2] = default("actuator_biasprm")[self.ctrl, 2] * kd


def get_domain_rand(env: ManagerBasedRlEnv) -> DomainRand:
  return env.event_manager.get_term_cfg(DR_TERM_NAME).func


def find_domain_rand(env: ManagerBasedRlEnv) -> DomainRand | None:
  """The env's DomainRand, or None if its config has no domain_rand term."""
  if any(DR_TERM_NAME in names for names in env.event_manager.active_terms.values()):
    return get_domain_rand(env)
  return None
