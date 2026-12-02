"""Visualize trajectory-optimized interception in the shared mjlab scene."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from fruitninja_rl.tasks.mdp.fruit_pool import get_fruit_pool
from fruitninja_trajopt.evaluate import (
    add_planning_options,
    make_trajopt_env_cfg,
    parse_planning_options,
    planner_config,
)
from fruitninja_trajopt.model import ActuatorModel, IiwaModel
from fruitninja_trajopt.multi_fruit import MultiFruitPolicy
from fruitninja_trajopt.planner import plan_intercept
from fruitninja_trajopt.replay import ReplayPolicy, load_replay
from mjlab.envs import ManagerBasedRlEnv


class TrajoptPolicy:
    """Solve one offline intercept per toss, then play its held joint targets."""

    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg
        self.model = IiwaModel.from_mjcf()
        self.act = ActuatorModel.from_robot(self.model)
        self.fns = self.model.casadi_functions()
        self.reset()

    def reset(self):
        self.actions = {}

    def __call__(self, _obs):
        env = self.env
        robot = env.scene["robot"]
        pool = get_fruit_pool(env)
        positions = pool.positions(env)[:, 0] - env.scene.env_origins
        velocities = pool.velocities(env)[:, 0]
        commands = []
        for i, tick in enumerate(env.episode_length_buf.tolist()):
            if tick == 0 or i not in self.actions:
                q = robot.data.joint_pos[i].cpu().numpy().copy()
                v = robot.data.joint_vel[i].cpu().numpy()
                result = plan_intercept(
                    self.model, self.act, q, v, positions[i].cpu().numpy(),
                    velocities[i].cpu().numpy(), self.cfg, self.fns,
                )
                self.actions[i] = result.best.actions_abs() if result.best else q[None, :]
                status = f"intercept at {result.best.T:.2f}s" if result.best else "no plan"
                print(f"[env {i}] {status} (planning {result.plan_time:.2f}s)", flush=True)
            actions = self.actions[i]
            commands.append(actions[min(tick, len(actions) - 1)])
        return torch.as_tensor(np.stack(commands), dtype=torch.float32, device=env.device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--viewer", choices=("auto", "viser", "native"), default="auto")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--fruit-mode", choices=("single", "multi"), default="single")
    ap.add_argument("--device", help="simulation device (defaults to the recording device for replay)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay", metavar="FILE", help="play recorded targets with the saved scene settings")
    add_planning_options(ap)
    args = ap.parse_args()

    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    viewer = args.viewer
    if viewer == "auto":
        has_display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        viewer = "native" if has_display else "viser"
    viewer_cls = NativeMujocoViewer if viewer == "native" else ViserPlayViewer

    if args.replay:
        try:
            metadata, actions = load_replay(args.replay)
        except (OSError, ValueError, KeyError) as error:
            ap.error(f"could not load replay: {error}")
        play_replay(viewer_cls, metadata, actions, args.device)
        return

    if args.num_envs < 1:
        ap.error("num-envs must be positive")
    ready, spawn_interval = parse_planning_options(ap, args)
    multi = args.fruit_mode == "multi"
    cfg = make_trajopt_env_cfg(
        args.num_envs, ready, args.reset_noise, multi_fruit=multi, spawn_interval_s=spawn_interval
    )
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg, device=args.device or "cpu")

    try:
        env.reset(seed=args.seed)
        policy_cls = MultiFruitPolicy if multi else TrajoptPolicy
        policy = policy_cls(env, planner_config(env, args))
        print("Offline IPOPT planning pauses simulation while solving. Use --replay for playback.",
              flush=True)
        viewer_cls(env, policy).run()
    finally:
        env.close()


def play_replay(viewer_cls, metadata, actions, device):
    from fruitninja_trajopt.model import BLADE_UP_READY_POS, default_joint_pos

    ready = BLADE_UP_READY_POS if metadata["ready_pose"] == "blade_up" else default_joint_pos()
    multi = metadata["fruit_mode"] == "multi"
    interval = metadata["spawn_interval"]
    cfg = make_trajopt_env_cfg(
        actions.shape[1], ready, metadata["reset_noise"], multi_fruit=multi,
        spawn_interval_s=tuple(interval) if interval is not None else None,
    )
    seed = metadata["seed"]
    cfg.seed = seed
    cfg.auto_reset = not multi
    env = ManagerBasedRlEnv(cfg, device=device or metadata["device"])
    try:
        if not np.isclose(env.step_dt, metadata["step_dt"]):
            raise ValueError("replay control timestep differs from the current scene")
        env.reset(seed=seed)
        policy = ReplayPolicy(env, actions)

        class ReplayViewer(viewer_cls):
            def _execute_step(self):
                if policy.finished:
                    return False
                stepped = super()._execute_step()
                if policy.finished:
                    self.pause()
                return stepped

            def reset_environment(self):
                env.seed(seed)
                super().reset_environment()

        print(f"Replaying {len(actions)} recorded steps. Use the viewer's reset to replay again.")
        ReplayViewer(env, policy).run()
    finally:
        env.close()


if __name__ == "__main__":
    main()
