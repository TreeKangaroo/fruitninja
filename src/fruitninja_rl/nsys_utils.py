"""All NVIDIA Nsight Systems (nsys) profiling code lives here.

Pass ``--nsys`` to train.py and run it under ``nsys profile`` to get a timeline
of CPU and GPU time for each part of PPO training (train.sbatch does this when
PROFILE=1). Without ``--nsys`` nothing here runs.

mjlab owns the training loop (mjlab train -> rsl_rl OnPolicyRunner.learn), so we
don't copy that loop. ``instrument`` (called by tasks/runner.py) wraps the
methods the loop calls in NVTX ranges, which nsys shows on the timeline and summarizes with
``nsys stats``. Each PPO iteration has:

  inference         alg.act: policy forward pass that samples actions
  simulation        env.step: action processing, rewards, observations, resets,
                    and video frames if --video True
    physics         sim.step: the MuJoCo Warp physics substeps (nested)
  storage           alg.process_env_step: write transitions to rollout storage
  compute_returns   alg.compute_returns: critic forward pass and GAE
  ppo_update        alg.update: minibatch forward passes, losses, adaptive LR
    backpropagation optimizer.zero_grad -> loss.backward -> grad clipping ->
                    optimizer.step, for each minibatch (nested)
  logging           logger.log: console, wandb, tensorboard
  checkpoint        runner.save

Recording window: the first ``--nsys-warmup-iters`` iterations include warmup
(CUDA graph capture, allocator growth), so recording starts after them with
cudaProfilerStart and stops after ``--nsys-iters`` more iterations with
cudaProfilerStop. Run nsys with ``--capture-range=cudaProfilerApi`` so it
records only that window.
"""

from __future__ import annotations

import contextlib
import functools
import sys
from typing import Any

import torch

# No mjlab imports here: importing mjlab imports fruitninja_rl.tasks, which
# imports this module, so an mjlab import would make the import circular.

DEFAULT_WARMUP_ITERS = 5
DEFAULT_ITERS = 20

_enabled = False
_warmup_iters = DEFAULT_WARMUP_ITERS
_iters = DEFAULT_ITERS


def is_enabled() -> bool:
  return _enabled


def setup_from_argv() -> None:
  """Remove ``--nsys``, ``--nsys-warmup-iters N`` and ``--nsys-iters N`` from
  sys.argv (mjlab's CLI would reject them) and apply them."""
  global _enabled, _warmup_iters, _iters
  rest: list[str] = []
  argv = sys.argv[1:]
  i = 0
  while i < len(argv):
    flag, eq, value = argv[i].partition("=")
    if flag == "--nsys":
      _enabled = True
    elif flag in ("--nsys-warmup-iters", "--nsys-iters"):
      if not eq:
        if i + 1 >= len(argv):
          sys.exit(f"{flag} needs a value")
        i += 1
        value = argv[i]
      if flag == "--nsys-iters":
        _iters = int(value)
      else:
        _warmup_iters = int(value)
    else:
      rest.append(argv[i])
    i += 1
  sys.argv[1:] = rest
  if _enabled and not torch.cuda.is_available():
    print("[WARN] --nsys needs a CUDA GPU; profiling annotations are off.")
    _enabled = False


def _annotate(obj: Any, method: str, name: str) -> None:
  """Replace ``obj.method`` with a version that runs inside NVTX range ``name``."""
  fn = getattr(obj, method)

  @functools.wraps(fn)
  def wrapped(*args, **kwargs):
    torch.cuda.nvtx.range_push(name)
    try:
      return fn(*args, **kwargs)
    finally:
      torch.cuda.nvtx.range_pop()

  setattr(obj, method, wrapped)


def _annotate_backprop(optimizer: Any) -> None:
  """Open ``backpropagation`` at ``optimizer.zero_grad()`` and close it after
  ``optimizer.step()``. rsl_rl's PPO.update calls them around loss.backward()
  and gradient clipping, so this covers the backward pass without copying
  update()."""
  is_open = False
  zero_grad = optimizer.zero_grad

  @functools.wraps(zero_grad)
  def zero_grad_and_open(*args, **kwargs):
    nonlocal is_open
    if not is_open:
      torch.cuda.nvtx.range_push("backpropagation")
      is_open = True
    return zero_grad(*args, **kwargs)

  def close(_optimizer, _args, _kwargs):
    nonlocal is_open
    if is_open:
      torch.cuda.nvtx.range_pop()
      is_open = False

  optimizer.zero_grad = zero_grad_and_open
  optimizer.register_step_post_hook(close)


def instrument(runner: Any, num_learning_iterations: int) -> None:
  """Add NVTX ranges and the recording window to an rsl_rl OnPolicyRunner."""
  _annotate(runner.alg, "act", "inference")
  _annotate(runner.env, "step", "simulation")
  _annotate(runner.env.unwrapped.sim, "step", "physics")
  _annotate(runner.alg, "process_env_step", "storage")
  _annotate(runner.alg, "compute_returns", "compute_returns")
  _annotate(runner.alg, "update", "ppo_update")
  _annotate_backprop(runner.alg.optimizer)

  start_at, stop_at = _warmup_iters, _warmup_iters + _iters
  if stop_at > num_learning_iterations:
    print(
      f"[WARN] --agent.max-iterations {num_learning_iterations} ends before the "
      f"nsys window ({start_at} warmup + {stop_at - start_at} recorded); the trace will be "
      "shorter or empty."
    )
  if start_at == 0:
    torch.cuda.profiler.start()
    print("[INFO] nsys: recording started.")

  # logger.log runs once at the end of each iteration: open and close the
  # recording window there, at iteration boundaries.
  log = runner.logger.log

  @functools.wraps(log)
  def log_and_window(*args, **kwargs):
    torch.cuda.nvtx.range_push("logging")
    try:
      log(*args, **kwargs)
    finally:
      torch.cuda.nvtx.range_pop()
    done = kwargs["it"] + 1 - kwargs["start_it"]
    if done == start_at and start_at > 0:
      torch.cuda.profiler.start()
      print(f"[INFO] nsys: recording the next {stop_at - start_at} iterations.")
    elif done == stop_at:
      torch.cuda.synchronize()  # let queued GPU work land inside the window
      torch.cuda.profiler.stop()
      print("[INFO] nsys: recording stopped; training continues untraced.")

  runner.logger.log = log_and_window


def range_(name: str):
  """NVTX range context manager, or a no-op without --nsys."""
  if not _enabled:
    return contextlib.nullcontext()
  return torch.cuda.nvtx.range(name)
