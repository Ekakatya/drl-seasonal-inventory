"""Which parts of the state drive the order? A regression study of the learned and the optimal policy.

    python scripts/policy_regression.py

For each setting (season 7/3, p in {4, 9}, l in {2, 3}) we run the optimal policy and the
trained PPO policies (greedy, 3 seeds) for 100,000 periods on the same demand path and record
the states they visit and the orders they place. Then we regress the order on the state:

    M1  q = a + b * IP                                   one order-up-to level, no season
    M2  q = a_phase + b * IP                             seasonal base-stock structure
    M3  q = a_phase + b0 * s0 + b1 * s1 (+ b2 * s2)      seasonal, pipeline positions weighted separately

IP = inventory position = s0 + s1 + ... (stock plus everything on order). The R^2 values show how
much of each policy a simple rule explains, the drop in R^2 when one input is removed from M3
shows which input matters most, and the phase intercepts of M2 give the implied order-up-to
level per phase (a_phase / -b).

Writes results/rl/policy_regression.md, results/rl/policy_mean_order_by_phase.json
and figures/rl_policy_orders.png (average order per phase for the optimal, PPO and lead-time-aware policies).
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from stable_baselines3 import PPO  # noqa: E402

from rl_eval import greedy_actions  # noqa: E402
from seasonal_inventory import Season, base_stock_actions, demand_path, seasonal_levels, simulate  # noqa: E402

LAMS = [7, 7, 7, 7, 3, 3, 3, 3]
PERIODS = 100_000
RL = os.path.join(ROOT, "results", "rl")


def visited(season, acts, demands):
    """States visited and orders placed when the policy runs on the demand path."""
    l = season.l
    pipeline, rows = [0] * l, []
    for t, d in enumerate(demands):
        k = t % season.K
        s0 = min(pipeline[0], 50)
        idx = (s0,) + tuple(min(x, 20) for x in pipeline[1:])
        q = int(acts[k][idx])
        rows.append((k,) + idx + (q,))
        left = max(s0 - d, 0)
        pipeline = ([left + pipeline[1]] + pipeline[2:] + [q]) if l > 1 else [left + q]
    return np.array(rows[1000:])      # drop the warm-up from the empty start


def r2(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return 1 - resid.var() / y.var(), beta


def fit(data, K, l):
    phase, pipe, q = data[:, 0].astype(int), data[:, 1:1 + l].astype(float), data[:, -1].astype(float)
    ip = pipe.sum(axis=1)
    D = np.eye(K)[phase]                      # one dummy per phase (no common intercept)
    one = np.ones((len(q), 1))
    out = {}
    out["M1"], _ = r2(np.column_stack([one, ip]), q)
    out["M2"], b2 = r2(np.column_stack([D, ip]), q)
    out["M3"], b3 = r2(np.column_stack([D, pipe]), q)
    out["levels"] = list(-b2[:K] / b2[K])     # implied order-up-to level per phase
    out["mean_order"] = [float(q[phase == k].mean()) for k in range(K)]
    out["b_ip"] = b2[K]
    out["b_pipe"] = list(b3[K:])
    # importance: drop in R^2 of M3 when one input is left out
    drops = {"phase": out["M3"] - r2(np.column_stack([one, pipe]), q)[0]}
    for j in range(l):
        keep = [i for i in range(l) if i != j]
        drops[f"s{j}"] = out["M3"] - r2(np.column_stack([D, pipe[:, keep]]), q)[0]
    out["drop"] = drops
    return out


def main():
    lines = ["# Regression of the order on the state (visited states, 100,000 periods)", "",
             "M1: q = a + b·IP.  M2: q = a_phase + b·IP.  M3: q = a_phase + b0·s0 + b1·s1 (+ b2·s2).  "
             "IP = inventory position. PPO: greedy policy, mean over 3 seeds.", "",
             "| p | l | Policy | R² M1 | R² M2 | R² M3 | b (IP) in M2 | b0, b1, b2 in M3 | R² drop without phase | "
             "R² drop without s0 / s1 / s2 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    level_data = {}
    for p in (4, 9):
        for l in (2, 3):
            season = Season(LAMS, p, l)
            demands = demand_path(season, PERIODS, seed=7)
            policies = {"Optimal": [season.optimal_actions()]}
            policies["PPO"] = []
            for seed in range(3):
                m = PPO.load(os.path.join(RL, "models", f"ppo_s7-3_p{p:g}_l{l}_phase_seed{seed}.zip"), device="cpu")
                policies["PPO"].append(greedy_actions(m, season, True))
            policies["LT-aware rule"] = [base_stock_actions(season, seasonal_levels(season, 0.0, True))]
            for name, acts_list in policies.items():
                fits = [fit(visited(season, acts, demands), season.K, l) for acts in acts_list]
                mean = lambda key: float(np.mean([f[key] for f in fits]))
                pipe = np.mean([f["b_pipe"] for f in fits], axis=0)
                drop = {k: float(np.mean([f["drop"][k] for f in fits])) for k in fits[0]["drop"]}
                lines.append(
                    f"| {p} | {l} | {name} | {mean('M1'):.2f} | {mean('M2'):.2f} | {mean('M3'):.2f} | "
                    f"{mean('b_ip'):.2f} | {', '.join(f'{b:.2f}' for b in pipe)} | {drop['phase']:.2f} | "
                    f"{' / '.join(f'{drop[f's{j}']:.2f}' for j in range(l))} |")
                level_data[(p, l, name)] = np.mean([f["mean_order"] for f in fits], axis=0).tolist()
    open(os.path.join(RL, "policy_regression.md"), "w").write("\n".join(lines) + "\n")
    json.dump({f"p{k[0]}_l{k[1]}_{k[2]}": v for k, v in level_data.items()},
              open(os.path.join(RL, "policy_mean_order_by_phase.json"), "w"), indent=1)
    print("\n".join(lines))
    plot(level_data)


def plot(level_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    style = {"Optimal": ("#003359", "-", "o"), "PPO": ("#0065BD", "-", "s"), "LT-aware rule": ("#9E9E9E", "--", "^")}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    for ax, l in zip(axes, (2, 3)):
        ax.axvspan(-0.5, 3.5, color="#E8F0F8", lw=0)
        ax.text(1.5, 0.97, "high season (mean 7)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        ax.text(5.5, 0.97, "low season (mean 3)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
        arrive = [LAMS[(k + l) % 8] for k in range(8)]
        ax.step(np.arange(9) - 0.5, arrive + arrive[-1:], where="post", color="#E37222", lw=1, ls=":",
                label="mean demand when the order arrives")
        for name, (c, ls, mk) in style.items():
            ax.plot(range(8), level_data[(4, l, name)], color=c, ls=ls, marker=mk, ms=4, lw=1.5, label=name)
        ax.set_title(f"season 7/3, p = 4, l = {l}", fontsize=9)
        ax.set_xticks(range(8), [f"φ={k}" for k in range(8)])
        ax.set_xlabel("phase in which the order is placed")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("average order (units)")
    axes[0].set_ylim(0, 11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(ROOT, "figures", "rl_policy_orders.png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
