"""Training runner for the slicing tasks: mjlab's runner plus optional
Nsight Systems profiling (all profiling code is in fruitninja_rl/nsys_utils.py)."""

from mjlab.rl import MjlabOnPolicyRunner

from fruitninja_rl import nsys_utils


class NsysOnPolicyRunner(MjlabOnPolicyRunner):
  """Behaves exactly like MjlabOnPolicyRunner (including in play) unless train.py
  got --nsys."""

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
    if nsys_utils.is_enabled():
      if self.is_distributed:
        print("[WARN] --nsys supports single-GPU training only; profiling is off.")
      else:
        nsys_utils.instrument(self, num_learning_iterations)
    return super().learn(num_learning_iterations, init_at_random_ep_len)

  def save(self, path: str, infos=None) -> None:
    with nsys_utils.range_("checkpoint"):
      super().save(path, infos)
