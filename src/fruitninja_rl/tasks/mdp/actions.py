"""The IK action with command latency and control-rate jitter (domain_rand).

``DelayedDifferentialIKAction`` is mjlab's ``DifferentialIKAction`` (6D
blade-pose delta -> DLS IK -> joint targets) with two per-env effects:

  * action delay: the pose delta applied this step is the one the policy sent
    ``act_lag`` policy steps ago (zeros, i.e. "hold the current pose", until
    there is enough history after a reset);
  * control-rate jitter: with probability ``hold_prob`` per step the controller
    misses the new command and keeps tracking the previous target pose.

Both come from the ``domain_rand`` event; without it (or at nominal values,
lag 0 and hold 0) the term behaves exactly like ``DifferentialIKAction``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import DifferentialIKAction, DifferentialIKActionCfg

from .domain_rand import MAX_LAG, find_domain_rand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["DelayedDifferentialIKAction", "DelayedDifferentialIKActionCfg"]


@dataclass(kw_only=True)
class DelayedDifferentialIKActionCfg(DifferentialIKActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> DelayedDifferentialIKAction:
    return DelayedDifferentialIKAction(self, env)


class DelayedDifferentialIKAction(DifferentialIKAction):
  def __init__(self, cfg: DelayedDifferentialIKActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    # Newest first: queue[:, 0] is this step's command.
    self._queue = torch.zeros(self.num_envs, MAX_LAG + 1, self.action_dim, device=self.device)
    # False until the first command after a reset has set a target pose.
    self._has_target = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def process_actions(self, actions: torch.Tensor) -> None:
    dr = find_domain_rand(self._env)
    if dr is None:
      super().process_actions(actions)
      self._has_target[:] = True
      return
    self._queue = self._queue.roll(1, dims=1)
    self._queue[:, 0] = actions
    lag = dr.values["act_lag"].clamp(0, MAX_LAG)
    delayed = self._queue[torch.arange(self.num_envs, device=self.device), lag]

    prev_pos = self._desired_pos.clone()
    prev_quat = self._desired_quat.clone()
    super().process_actions(delayed)
    # The policy's own command is what "last action" means to it.
    self._raw_actions[:] = actions
    hold = self._has_target & (
      torch.rand(self.num_envs, device=self.device) < dr.values["hold_prob"]
    )
    self._desired_pos[hold] = prev_pos[hold]
    self._desired_quat[hold] = prev_quat[hold]
    self._has_target[:] = True

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._queue[env_ids] = 0.0
    self._has_target[env_ids] = False
