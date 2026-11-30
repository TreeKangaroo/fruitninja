# Fruit Ninja Robot

KUKA LBR iiwa 14 slicing falling fruit in simulation: comparing trajectory
optimization with reinforcement learning ([proposal](FruitNinjaProposal.pdf)).
Built on [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp + rsl_rl PPO).

## Setup

```bash
uv sync    # creates .venv with mjlab, torch, mujoco-warp, ...
```

## Layout

```
src/
  fruitninja_common/            # shared by RL and trajopt
    assets/iiwa14/              # unmodified MuJoCo Menagerie kuka_iiwa_14
    robot.py                    # iiwa EntityCfg: actuators, limits, ready pose
    blade.py                    # toy blade rigidly mounted on the flange
    fruit.py                    # fruit sphere + TRAJECTORIES (where/how fruit spawn)
    slicing.py                  # THE cut condition (numpy or torch)
  fruitninja_rl/
    tasks/
      __init__.py               # registers "Fruitninja-Slice-Iiwa" with mjlab
      slicing_env_cfg.py        # the whole MDP: scene, actions, obs, rewards, ...
      rl_cfg.py                 # PPO hyperparameters
      mdp/                      # task-specific obs/reward/termination/metric terms
    scripts/
      train.py, play.py         # thin wrappers around mjlab's train/play
      smoke_test.py             # scripted-policy sanity check
      profile_eval.py           # time-to-intercept + computation profiling
      make_test_set.py          # the fixed held-out test set (eval/test_set_v1.json)
      eval_test_set.py          # score a policy on that test set
      dr_ablation.py            # domain-randomization ablation: train + table
eval/test_set_v1.json           # 200 fixed test settings; do not regenerate
```

The task is found by mjlab through the `mjlab.tasks` entry point in
`pyproject.toml`, so mjlab's own CLIs work too (`uv run list-envs`,
`uv run train Fruitninja-Slice-Iiwa`, `uv run play Fruitninja-Slice-Iiwa`).

## The RL task

Two variants share observation/action spaces (checkpoints transfer between
them). Pick one with `--fruit-mode multi|single` on `train`/`play` (default
`multi`), or by task id: `Fruitninja-Slice-Iiwa` (multi) and
`Fruitninja-Slice-Iiwa-Single`. **Single:** one fruit per episode, which ends as
soon as the fruit is sliced or lands (2 s cap). The rest of this section
describes multi.

- **Episode:** a 10 s stream of fruit (500 steps at 50 Hz). The first fruit
  drops at reset and each next one follows after a random 0.15–0.6 s gap
  (`SPAWN_INTERVAL_S` in `fruit.py`), about 27 per episode, with up to
  `NUM_FRUIT_SLOTS` = 4 in the air at once (a spawn is skipped while all 4
  slots are busy). Each takes ~0.55 s to fall. Slicing does **not** end the
  episode; only the clock does.
- **Trajectories** (both variants): each fruit independently picks an entry of
  `TRAJECTORIES` in `fruit.py`, in proportion to its `weight` (1 each, 0.5 for
  each `yvel` direction). Axes: x forward from the robot, y sideways, z up.

  | name | release x [m] | release y [m] | release z [m] | velocity [m/s] |
  |---|---|---|---|---|
  | `straight` | 0.45–0.70 | ±0.30 | 1.40–1.70 | 0 |
  | `xvel` | 0.79–0.885 | ±0.30 | 1.40–1.70 | vx -0.75 to -0.50 |
  | `zvel` | 0.45–0.70 | ±0.30 | 1.40–1.585 | vz -1.5 to 1.5 (up or down) |
  | `yvel_pos` | 0.45–0.70 | -0.489 to -0.039 | 1.40–1.70 | vy 0.50 to 0.75 |
  | `yvel_neg` | 0.45–0.70 | 0.039 to 0.489 | 1.40–1.70 | vy -0.75 to -0.50 |

  All peak at 1.4–1.7 m and cross blade height (z = 0.70 m) within
  x = 0.45–0.70 m, y = ±0.30 m; `zvel` only changes when they get there
  (0.26–0.60 s after release, vs 0.38–0.45 s). To add a trajectory, add an entry to the dict. To
  change the mix for a training run:
  `--env.events.fruit-pool.params.trajectories.xvel.weight 2`.
- **Fruit lifecycle** (`tasks/mdp/fruit_pool.py`): red while whole, green once
  sliced (it keeps falling), and it disappears when it reaches the floor. Each
  env has `NUM_FRUIT_SLOTS` reusable slots, and each slot has a red and a green
  body; cutting a fruit hands its state to the green one. The viewers need no
  special support.
- **Robot:** iiwa 14 with a rigid toy blade on the flange (see below). It starts
  in a "ready" pose with the blade level across the drop zone, edge up.
- **Action (6D):** blade-center pose delta → damped least-squares (DLS) IK →
  joint position targets (mjlab `DifferentialIKAction`), at 50 Hz.
- **Observation (privileged):** joint pos/vel, EE pos/quat/vel, every
  unsliced fruit in the air, lowest first (position relative to the EE,
  velocity, valid flag, semi-axes = radius x3, is-bomb flag = 0; zeros for
  empty slots), last action. The semi-axes and bomb flag are reserved for
  ellipsoid fruit and bombs. The actor sees the fruit through the randomized
  observation delay; the critic sees the current state. Checkpoints trained
  before the semi-axes/bomb slots were added (7 features per fruit, not 11)
  do not load.
- **Cut condition** (`fruitninja_common/slicing.py`): within one control step,
  the blade *center* passes within `HIT_RADIUS` (= fruit radius) of the fruit
  center while the blade itself moves at ≥ `MIN_BLADE_SPEED` (1.0 m/s). The check uses closest
  approach over the step, so fast pass-throughs between steps are not missed. The fruit
  does not collide with the robot.
- **Rewards:** +10 per fruit sliced and -5 per fruit that hits the floor
  unsliced (both sparse), `staged_slice_reward` shaping (scored for every
  fruit in the air, the best one counts), and penalties on action rate, joint
  position limits and joint velocity limits.
- **Logged metrics** (`Episode_Metrics/*`, per episode): `slice_rate`
  (sliced / (sliced + missed)), `fruits_sliced`, `fruits_missed`,
  `fruits_spawned`, `peak_fruits_in_air`, `peak_blade_speed`,
  `intercept_time_total` (sum of spawn-to-slice sim time over sliced fruit;
  mean time to intercept = `intercept_time_total / fruits_sliced`).

## Usage

```bash
# Sanity check (CPU is fine): idle policy never slices, scripted chaser does (one full episode each).
uv run python -m fruitninja_rl.scripts.smoke_test

# Train (GPU). Any config field can be overridden from the CLI; see --help.
uv run python -m fruitninja_rl.scripts.train --env.scene.num-envs 4096
uv run python -m fruitninja_rl.scripts.train --env.scene.num-envs 64 --gpu-ids None  # CPU debug

# Look at the environment with no policy (zero action = arm holds its pose)
uv run python -m fruitninja_rl.scripts.play --viewer viser

# Watch a trained policy in the browser (http://localhost:8080)
uv run python -m fruitninja_rl.scripts.play --viewer viser \
    --checkpoint-file logs/rsl_rl/iiwa_slice/<run>/model_<N>.pt

# Profile: per-fruit time to intercept (sim time) vs. computation (policy wall
# time, FLOPs), end-to-end per fruit; optional torch.profiler trace. 1 env by default.
uv run python -m fruitninja_rl.scripts.profile_eval \
    --checkpoint-file logs/rsl_rl/iiwa_slice/<run>/model_<N>.pt --episodes 10 --flops \
    [--torch-profile logs/profile] [--output logs/profile/rl.json]

# Training-iterations ablation: profile_eval each checkpoint (model_10, model_100, ...)
# with --num-envs 64 --episodes 192 --output logs/ablation/iters_<N>.json, then plot
# % of fruit sliced vs. time since release, one line per checkpoint:
uv run python -m fruitninja_rl.scripts.plot_success_vs_time logs/ablation/iters_*.json

# Reward ablation (scripts/ablation.py): 14 variants x 3 seeds, same PPO settings
# and budget. Each variant drops one reward term (the staged_slice_reward factors
# via its use_* params), plus sparse 0/1 baselines with and without the regularizers.
# Compared on Episode_Metrics/slice_rate, never on return.
uv run python -m fruitninja_rl.scripts.ablation --list      # jobs and their overrides
sbatch src/fruitninja_rl/scripts/ablation.sbatch            # all 42 runs on Slurm
uv run python -m fruitninja_rl.scripts.ablation --collect   # curves + final table -> logs/ablation/

# Domain-randomization ablation (scripts/dr_ablation.py): 7 variants x 3 seeds
# (none, all, and all-minus-one for each group), each scored on the same fixed
# test set, eval/test_set_v1.json (200 settings + their throw lists, seed 0).
uv run python -m fruitninja_rl.scripts.dr_ablation --list       # jobs and their flags
sbatch src/fruitninja_rl/scripts/dr_ablation.sbatch             # all 21 runs on Slurm
sbatch src/fruitninja_rl/scripts/dr_eval.sbatch                 # score them all + table
uv run python -m fruitninja_rl.scripts.dr_ablation --table      # -> logs/dr_ablation/
# Score one policy (or the scripted chaser) on the test set:
uv run python -m fruitninja_rl.scripts.eval_test_set --checkpoint-file <model>.pt
uv run python -m fruitninja_rl.scripts.eval_test_set --agent chase --suites nominal act_lag_4

tensorboard --logdir logs/rsl_rl   # or set logger="wandb" in rl_cfg.py
```

## Domain randomization

`tasks/mdp/domain_rand.py` defines every randomized factor (`FACTORS`) in five
groups. All are off by default, so the default task is the unrandomized one;
switch a group on with `--env.events.domain-rand.params.<group> True`.

| group | factors (training range = test-set range) |
|---|---|
| `latency` | fruit-observation delay 0–4 steps, action delay 0–2 steps (20 ms each), chance 0–0.2 per step that the controller misses a command (jitter) |
| `dynamics` | joint friction 0–3% of effort limit, armature, link mass+inertia, PD kp, kd ×0.8–1.2; blade mass+inertia ×0.5–1.5 |
| `fruit_size` | fruit radius = hit radius 3–5 cm (observed) |
| `timing` | gap between throws ×0.5–1.5 |
| `blade_speed` | minimum blade speed for a cut 0.4–0.8 m/s |

Fruit mass/friction and lighting/camera pose are left out on purpose. The fruit
never collides and the cut is geometric, so its mass and friction cannot change
anything. The policy observes state, not images, so lighting and camera pose
cannot either. With the stiff 10 Hz PD position control, joint friction of this
size has only a small effect.

**Fixed test set.** Every policy is scored on the same 200 settings
(`eval/test_set_v1.json`, from `make_test_set.py --seed 0`). Each setting has
one sampled value per factor and a full list of throws (gaps, trajectory kinds,
start states). `eval_test_set.py` runs one env per setting, replays its throws
(`FruitPool.set_schedule`), and pins its parameters (`DomainRand.set_fixed`). The
policy acts deterministically and the eval is seeded, so a checkpoint always gets
the same score. Suites reuse the same throws with different parameters:
`nominal`, `full`, `only_<group>`, `obs_lag_<k>`, `act_lag_<k>`. A policy trained
without randomization therefore gets no easier test than one trained with it.

## The blade

`fruitninja_common/blade.py` adds a rigid (jointless) body `blade` to `link7`:
a 6 cm cylindrical hilt, then a 40 × 5 × 0.5 cm box along the flange axis
(0.4 kg in total). It collides with the floor and the arm but not with the
fruit. A red, visual-only strip marks the cutting edge, which is the long side
at +x in the blade frame. Everything is in `mjData`:

| what | name | read with |
|---|---|---|
| blade frame | body `blade` | `data.xpos`, `data.xmat` / entity `body_*` |
| blade center (= IK/obs end effector) | site `blade_center` | `data.site_xpos` |
| cutting edge endpoints | sites `blade_edge_base`, `blade_edge_tip` | `data.site_xpos` |

Names and dimensions are constants in `blade.py`. In mjlab the names are
prefixed with the entity name (e.g. `robot/blade_edge_tip`). If you change the
blade or the ready pose, recompute `LINK_INERTIA` in `robot.py` (it sets the
PD gains).
