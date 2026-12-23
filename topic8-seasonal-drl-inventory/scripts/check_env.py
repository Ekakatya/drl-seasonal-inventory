"""Sanity checks for the RL environment (about 30 seconds).

    python scripts/check_env.py

1. Gymnasium's own interface check (spaces, reset/step signatures).
2. The environment and the exact model agree: the lead-time-aware seasonal base-stock rule
   is run in the environment for 200,000 periods and its simulated average cost is compared
   with the exact value from Season.average_cost. They should differ by well under 1 %.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gymnasium.utils.env_checker import check_env  # noqa: E402

from rl_env import SeasonalLostSalesEnv  # noqa: E402
from seasonal_inventory import Season, base_stock_actions, seasonal_levels  # noqa: E402

LAMS = [7, 7, 7, 7, 3, 3, 3, 3]


def run(p, l, periods=200_000):
    season = Season(LAMS, p, l)
    acts = base_stock_actions(season, seasonal_levels(season, 0.0, lead_time_aware=True))
    exact = season.average_cost(acts)

    env = SeasonalLostSalesEnv(LAMS, p, l, episode_length=periods + 1, seed=1)
    env.reset(seed=1)
    total = 0.0
    for _ in range(periods):
        s0 = min(env.pipeline[0], 50)
        idx = (s0,) + tuple(min(x, 20) for x in env.pipeline[1:])
        _, _, _, _, info = env.step(int(acts[env.phase][idx]))
        total += info["cost"]
    sim = total / periods
    diff = 100 * (sim - exact) / exact
    print(f"p = {p}, l = {l}: exact {exact:.4f}, simulated {sim:.4f}  ({diff:+.2f} %)")
    return abs(diff)


if __name__ == "__main__":
    check_env(SeasonalLostSalesEnv(LAMS, 4, 2, seed=0))
    check_env(SeasonalLostSalesEnv(LAMS, 4, 3, use_phase=False, seed=0))
    print("gymnasium check_env: passed")
    worst = max(run(p, l) for p in (4, 9) for l in (2, 3))
    print("environment matches the exact model" if worst < 1.0 else "WARNING: environment and exact model differ")
