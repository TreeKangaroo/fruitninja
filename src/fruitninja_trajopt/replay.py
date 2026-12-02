"""Record joint targets and replay them in the same seeded mjlab scene."""

import json

import numpy as np
import torch

from fruitninja_common.robot import JOINT_NAMES


class ReplayRecorder:
  def __init__(self, env, path, args):
    self.env = env
    self.path = path
    self.metadata = {
      "version": 1,
      "fruit_mode": args.fruit_mode,
      "ready_pose": args.ready_pose,
      "reset_noise": args.reset_noise,
      "spawn_interval": args.spawn_interval,
      "seed": env.cfg.seed,
      "device": str(env.device),
      "step_dt": env.step_dt,
    }
    self.actions = []

  def step(self, actions):
    self.actions.append(actions.detach().cpu().numpy().copy())
    return self.env.step(actions)

  def save(self):
    with open(self.path, "wb") as file:
      np.savez_compressed(file, metadata=json.dumps(self.metadata), actions=np.stack(self.actions))


def load_replay(path):
  with np.load(path, allow_pickle=False) as archive:
    metadata = json.loads(archive["metadata"].item())
    actions = archive["actions"]
  if metadata.get("version") != 1:
    raise ValueError("unsupported replay format")
  if (
    actions.ndim != 3 or min(actions.shape[:2]) < 1
    or actions.shape[2] != len(JOINT_NAMES) or not np.isfinite(actions).all()
  ):
    raise ValueError("invalid replay joint targets")
  return metadata, actions


class ReplayPolicy:
  def __init__(self, env, actions):
    self.actions = torch.as_tensor(actions, dtype=torch.float32, device=env.device)
    self.index = 0

  @property
  def finished(self):
    return self.index >= len(self.actions)

  def reset(self):
    self.index = 0

  def __call__(self, _obs):
    action = self.actions[self.index]
    self.index += 1
    return action
