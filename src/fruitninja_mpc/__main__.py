"""Run multi-fruit task and motion planning with finite-horizon MPC."""

from fruitninja_intercept.__main__ import main
from fruitninja_mpc.controller import MPCPlanner


if __name__ == "__main__":
  main(MPCPlanner, __doc__)
