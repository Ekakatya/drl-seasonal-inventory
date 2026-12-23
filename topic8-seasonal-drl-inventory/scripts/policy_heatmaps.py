"""Heatmaps of the optimal, PPO and lead-time-aware policies in one setting.

    python scripts/policy_heatmaps.py --lams 7,7,7,7,3,3,3,3 --p 4 --l 3

Figure 1 (figures/heatmap_phase_ip_<setting>.png): average order by season phase (x) and inventory
position (y) over 100,000 simulated periods on the same demand path; cells visited fewer than 30 times
are left blank. This shows when in the season each policy orders and how strongly it reacts to the stock.

Figure 2 (figures/heatmap_pipeline_<setting>.png): the order itself as a function of the stock on hand s0
(x) and the order arriving next s1 (y) in two phases, one before the switch to the high season and one
before the switch to the low season; the remaining pipeline is fixed at its most frequent value.

PPO: the seed with the median exact gap of the three (the representative run).
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from stable_baselines3 import PPO  # noqa: E402

from rl_eval import greedy_actions  # noqa: E402
from seasonal_inventory import Season, base_stock_actions, best_of, demand_path, seasonal_levels  # noqa: E402
from policy_regression import visited  # noqa: E402

RL = os.path.join(ROOT, "results", "rl")


def tag(lams, p, l):
    return f"s{lams[0]:g}-{lams[-1]:g}_p{p:g}_l{l}"


def policies(lams, p, l):
    season = Season(lams, p, l)
    out = {"Optimal": season.optimal_actions()}
    runs = []
    for seed in range(3):
        name = f"ppo_{tag(lams, p, l)}_phase_seed{seed}"
        f = os.path.join(RL, name + ".json")
        if os.path.exists(f):
            runs.append((json.load(open(f))["final_gap_pct"], seed, name))
    runs.sort()
    gap, seed, name = runs[len(runs) // 2]
    model = PPO.load(os.path.join(RL, "models", name + ".zip"), device="cpu")
    out[f"PPO (seed {seed})"] = greedy_actions(model, season, True)
    z_grid = [round(-1 + 0.1 * i, 2) for i in range(41)]
    _, (z,) = best_of(season, [((z,), base_stock_actions(season, seasonal_levels(season, z, True))) for z in z_grid])
    out["Lead-time-aware rule"] = base_stock_actions(season, seasonal_levels(season, z, True))
    return season, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", default="7,7,7,7,3,3,3,3")
    ap.add_argument("--p", type=float, default=4)
    ap.add_argument("--l", type=int, default=3)
    a = ap.parse_args()
    lams = [float(x) for x in a.lams.split(",")]
    season, pols = policies(lams, a.p, a.l)
    K, l = season.K, season.l
    demands = demand_path(season, 100_000, seed=7)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    setting = tag(lams, a.p, l)
    title = f"season {lams[0]:g}/{lams[-1]:g}, p = {a.p:g}, l = {l}"

    # ---------- figure 1: phase x inventory position
    data = {name: visited(season, acts, demands) for name, acts in pols.items()}
    ip_max = int(max(np.percentile(d[:, 1:1 + l].sum(axis=1), 99.5) for d in data.values())) + 1
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, (name, d) in zip(axes, data.items()):
        ip = d[:, 1:1 + l].sum(axis=1).astype(int)
        grid = np.full((ip_max + 1, K), np.nan)
        for k in range(K):
            for v in range(ip_max + 1):
                m = (d[:, 0] == k) & (ip == v)
                if m.sum() >= 30:
                    grid[v, k] = d[m, -1].mean()
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=14,
                       extent=(-0.5, K - 0.5, -0.5, ip_max + 0.5))
        ax.axvline(3.5, color="#E37222", lw=1, ls=":")
        ax.set_title(name, fontsize=10)
        ax.set_xticks(range(K), [f"{k}" for k in range(K)])
        ax.set_xlabel("phase φ (0–3 high, 4–7 low season)")
    axes[0].set_ylabel("inventory position (stock + on order)")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("average order")
    fig.suptitle(f"Average order by phase and inventory position, {title}", fontsize=10)
    fig.savefig(os.path.join(ROOT, "figures", f"heatmap_phase_ip_{setting}.png"), dpi=200, facecolor="white",
                bbox_inches="tight")
    plt.close(fig)

    # ---------- figure 2: s0 x s1 in two phases
    d0 = data["Optimal"]
    rest = tuple(int(np.bincount(d0[:, 1 + j].astype(int)).argmax()) for j in range(2, l))
    show_phases = ((K // 2 - l) % K, (K - l) % K)   # orders that arrive just as the low / high season starts
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True, sharey=True)
    for r, k in enumerate(show_phases):
        for c, (name, acts) in enumerate(pols.items()):
            ax = axes[r, c]
            sl = (slice(0, 26), slice(0, 16)) + rest
            im = ax.imshow(acts[k][sl].T, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=14)
            if r == 0:
                ax.set_title(name, fontsize=10)
            if c == 0:
                arrive = "low" if lams[(k + l) % K] < lams[k] else "high"
                ax.set_ylabel(f"φ = {k} (arrives in {arrive} season)\ns1 = order arriving next")
            if r == 1:
                ax.set_xlabel("s0 = stock on hand")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("order quantity")
    extra = ", ".join(f"s{j} = {v}" for j, v in zip(range(2, l), rest))
    fig.suptitle(f"Order as a function of the pipeline, {title}" + (f" ({extra})" if extra else ""), fontsize=10)
    fig.savefig(os.path.join(ROOT, "figures", f"heatmap_pipeline_{setting}.png"), dpi=200, facecolor="white",
                bbox_inches="tight")
    print("written", setting)


if __name__ == "__main__":
    main()
