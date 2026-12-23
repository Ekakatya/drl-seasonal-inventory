"""Score every saved model again with the exact evaluator and update its result file.

    python scripts/reevaluate.py

Loads results/rl/models/<name>.zip for every results/rl/<name>.json, reads the greedy
policy in all (phase, state) pairs, evaluates it exactly and stores that as the final gap.
Use it to check the reported numbers against the saved networks. (Earlier versions of
train.py took the last evaluation just before the final gradient update; this script was
used once to bring those result files in line with the saved models.)
"""

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from stable_baselines3 import A2C, PPO  # noqa: E402

from rl_eval import exact_cost  # noqa: E402
from seasonal_inventory import Season  # noqa: E402

RL = os.path.join(ROOT, "results", "rl")

for f in sorted(glob.glob(os.path.join(RL, "*.json"))):
    if f.endswith("optimal_costs.json"):
        continue
    r = json.load(open(f))
    model = (PPO if r["algo"] == "ppo" else A2C).load(os.path.join(RL, "models", r["name"] + ".zip"), device="cpu")
    cost, _ = exact_cost(model, Season(r["lams"], r["p"], r["l"]), r["use_phase"])
    gap = 100 * (cost - r["optimal_cost"]) / r["optimal_cost"]
    point = {"steps": r["steps"], "cost": float(cost), "gap_pct": float(gap)}
    if r["curve"] and r["curve"][-1]["steps"] == r["steps"]:
        r["curve"][-1] = point
    else:
        r["curve"].append(point)
    changed = abs(gap - r["final_gap_pct"]) > 1e-6
    r["final_cost"], r["final_gap_pct"] = float(cost), float(gap)
    if cost < r["best_cost"]:
        r["best_cost"], r["best_gap_pct"], r["best_at_steps"] = float(cost), float(gap), r["steps"]
    json.dump(r, open(f, "w"), indent=1)
    print(f"{r['name']}: {gap:.3f} %" + ("  (updated)" if changed else ""))
