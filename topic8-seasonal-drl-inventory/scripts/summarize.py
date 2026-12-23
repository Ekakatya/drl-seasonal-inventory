"""Collect the main RL runs into one results table and draw the learning curves.

    python scripts/summarize.py

Reads results/rl/*.json (main runs only; tuning runs carry an _lr tag and are listed separately)
and results/B_seasonal_gaps_12_settings.txt (heuristics, from the notebook).
Writes results/rl/summary.md, results/rl/summary.csv and figures/rl_learning_curves.png.
"""

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.path.join(ROOT, "results", "rl")


def heuristics():
    """Gaps of the heuristics per (swing, p, l) from the notebook's table."""
    table = {}
    for fname in ("B_seasonal_gaps_12_settings.txt", "B_seasonal_gaps_l4.txt"):
        path = os.path.join(ROOT, "results", fname)
        if not os.path.exists(path):
            continue
        names = None
        for line in open(path):
            if line.strip().startswith("swing"):
                names = line.split("|")[1].split()
            m = re.match(r"(\d)/(\d)\s+(\d)\s+(\d)\s+([\d.]+) \|(.*)", line.strip())
            if m and names:
                vals = [float(v.rstrip("%")) for v in m.group(6).split()]
                table[(f"{m.group(1)}-{m.group(2)}", int(m.group(3)), int(m.group(4)))] = dict(zip(names, vals))
    return table


def best_constant_order(lams, p, l):
    """Exact gap of the best constant-order policy (order the same amount every period, ignore the state)."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from seasonal_inventory import Season, state_shape
    season = Season(lams, p, l)
    opt = season.average_cost()
    costs = [season.average_cost([np.full(state_shape(l), q)] * season.K) for q in range(0, 11)]
    q = int(np.argmin(costs))
    return 100 * (costs[q] - opt) / opt, q


def load_runs():
    runs = []
    for f in glob.glob(os.path.join(RL, "*.json")):
        if f.endswith("optimal_costs.json"):
            continue
        r = json.load(open(f))
        if "name" not in r:          # other result files in the folder (e.g. regression output)
            continue
        r["tuning"] = "_lr" in r["name"]
        r["gamma_test"] = "_g0." in r["name"]
        runs.append(r)
    return runs


def stats(xs):
    xs = np.array(xs)
    return f"{xs.mean():.1f} ± {xs.std(ddof=1) if len(xs) > 1 else 0:.1f}  ({xs.min():.1f}–{xs.max():.1f})"


def main():
    runs = load_runs()
    heur = heuristics()
    main_runs = [r for r in runs if not r["tuning"] and not r["gamma_test"]]
    groups = defaultdict(list)
    for r in main_runs:
        swing = f"{r['lams'][0]:g}-{r['lams'][-1]:g}"
        groups[(swing, int(r["p"]), int(r["l"]), r["algo"], r["use_phase"])].append(r)

    settings = sorted({k[:3] for k in groups}, key=lambda s: (s[0], s[1], s[2]))
    lines = ["# Learning agents vs. heuristics: gap to the exact optimum (%)", "",
             "Gap = (average cost of the policy − optimal average cost) / optimal average cost. "
             "PPO and A2C: greedy policy read from the trained network and evaluated exactly; "
             "mean ± sd over seeds (min–max).", "",
             "| Season | p | l | Optimum | Paper's base-stock | Best constant order | LT-aware | LT-aware capped | Myopic 2 | PPO | A2C | PPO without phase |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csv = ["season,p,l,policy,seed,final_gap_pct,best_gap_pct,stochastic_sim_gap_pct,steps,train_minutes"]
    for s in settings:
        h = heur.get((s[0].replace("-", "-"), s[1], s[2]), {})
        r0 = next(r for k, v in groups.items() if k[:3] == s for r in v)
        opt = r0["optimal_cost"]
        co_gap, co_q = best_constant_order(r0["lams"], s[1], s[2])
        cells = []
        for algo, phase in (("ppo", True), ("a2c", True), ("ppo", False)):
            rs = groups.get(s + (algo, phase), [])
            cells.append(stats([r["final_gap_pct"] for r in rs]) if rs else "–")
            for r in rs:
                csv.append(f"{s[0]},{s[1]},{s[2]},{algo}{'' if phase else '_nophase'},{r['seed']},"
                           f"{r['final_gap_pct']:.3f},{r['best_gap_pct']:.3f},{r['stochastic_sim_gap_pct']:.3f},"
                           f"{r['steps']},{r['train_minutes']:.1f}")
        fmt = lambda k: f"{h[k]:.1f}" if k in h else "–"
        lines.append(f"| {s[0].replace('-', '/')} | {s[1]} | {s[2]} | {opt:.3f} | {fmt('static')} | {co_gap:.1f} (q = {co_q}) | {fmt('LT-aw')} | "
                     f"{fmt('LT.cap')} | {fmt('myop2')} | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines += ["", "## Stochastic policy (network samples its order), simulated over 50,000 periods", "",
              "| Season | p | l | PPO | A2C | PPO without phase |", "|---|---|---|---|---|---|"]
    for s in settings:
        cells = []
        for algo, phase in (("ppo", True), ("a2c", True), ("ppo", False)):
            rs = groups.get(s + (algo, phase), [])
            cells.append(stats([r["stochastic_sim_gap_pct"] for r in rs]) if rs else "–")
        lines.append(f"| {s[0].replace('-', '/')} | {s[1]} | {s[2]} | {cells[0]} | {cells[1]} | {cells[2]} |")

    gam = [r for r in runs if r["gamma_test"]]
    if gam:
        r0 = gam[0]
        sw = f"{r0['lams'][0]:g}-{r0['lams'][-1]:g}"
        base = groups.get((sw, int(r0["p"]), int(r0["l"]), "ppo", True), [])
        g = r0["hyperparameters"].get("gamma", 0.999)
        lines += ["", f"## Discount factor check: PPO with γ = {g} vs. 0.99 (season {sw.replace('-', '/')}, "
                      f"p = {int(r0['p'])}, l = {int(r0['l'])})", "",
                  "| γ | Gap per seed | Mean | Sampled policy (mean) |", "|---|---|---|---|"]
        for label, rs in (("0.99", base), (f"{g}", gam)):
            rs = sorted(rs, key=lambda r: r["seed"])
            lines.append(f"| {label} | {', '.join(f'{r['final_gap_pct']:.1f}' for r in rs)} | "
                         f"{np.mean([r['final_gap_pct'] for r in rs]):.1f} | "
                         f"{np.mean([r['stochastic_sim_gap_pct'] for r in rs]):.1f} |")

    tuning = sorted([r for r in runs if r["tuning"]], key=lambda r: (r["algo"], r["final_gap_pct"]))
    if tuning:
        lines += ["", "## Tuning runs (season 7/3, p = 4, l = 2, seed 0, 1M steps)", "",
                  "| Algorithm | Learning rate | Entropy coef. | Final gap | Best gap during training | Minutes |",
                  "|---|---|---|---|---|---|"]
        for r in tuning:
            hp = r["hyperparameters"]
            lines.append(f"| {r['algo'].upper()} | {hp['lr']:g} | {hp['ent']:g} | {r['final_gap_pct']:.2f}% | "
                         f"{r['best_gap_pct']:.2f}% | {r['train_minutes']:.1f} |")

    open(os.path.join(RL, "summary.md"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(RL, "summary.csv"), "w").write("\n".join(csv) + "\n")
    print("\n".join(lines))
    plot_curves(groups, settings, heur)


def plot_curves(groups, settings, heur):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    # PPO without the phase stays above 40 % and would sit off this chart; it is in phase_value.png instead
    colors = {("ppo", True): "#0065BD", ("a2c", True): "#E37222"}
    labels = {("ppo", True): "PPO", ("a2c", True): "A2C"}
    n = len(settings)
    if n == 0:
        return
    ncol = min(n, 4)
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.7 * nrow), sharey=True, squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, s in zip(axes.flat, settings):
        for key, col in colors.items():
            for i, r in enumerate(groups.get(s + key, [])):
                xs = [c["steps"] / 1e6 for c in r["curve"]]
                ys = [c["gap_pct"] for c in r["curve"]]
                ax.plot(xs, ys, color=col, lw=1.3, alpha=0.85, label=labels[key] if i == 0 else None)
        h = heur.get(s, {})
        if "LT-aw" in h:
            ax.axhline(h["LT-aw"], color="#003359", ls="--", lw=1, label="lead-time-aware rule")
        ax.set_title(f"season {s[0].replace('-', '/')}, p = {s[1]}, l = {s[2]}", fontsize=9)
        ax.set_ylim(0, 30)
        ax.set_xlabel("training steps (millions)")
        ax.grid(axis="y", color="#E0E0E0", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("gap to optimum (%)")
    handles, labs = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=4, frameon=False)
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "rl_learning_curves.png"), dpi=200, facecolor="white")
    plt.close(fig)
    plot_phase_value(groups, settings, heur, plt)


def plot_phase_value(groups, settings, heur, plt):
    """Horizontal bars: every policy's gap in the settings where PPO was also trained without the phase."""
    with_np = [s for s in settings if groups.get(s + ("ppo", False))]
    if not with_np:
        return
    fig, axes = plt.subplots(1, len(with_np), figsize=(5.4 * len(with_np), 3.0), squeeze=False)
    for ax, s in zip(axes[0], with_np):
        h = heur.get(s, {})
        r0 = groups[s + ("ppo", True)][0]
        co_gap, co_q = best_constant_order(r0["lams"], s[1], s[2])
        mean = lambda key: float(np.mean([r["final_gap_pct"] for r in groups.get(s + key, [])]))
        rows = [("Paper's base-stock (one level)", h.get("static"), "#BDBDBD"),
                (f"Best constant order (q = {co_q})", co_gap, "#BDBDBD"),
                ("PPO without phase", mean(("ppo", False)), "#7F7F7F"),
                ("A2C with phase", mean(("a2c", True)), "#E37222"),
                ("Lead-time-aware rule, capped", h.get("LT.cap"), "#BDBDBD"),
                ("PPO with phase", mean(("ppo", True)), "#0065BD"),
                ("Myopic 2-period (knows demand model)", h.get("myop2"), "#BDBDBD")]
        rows = [r for r in rows if r[1] is not None]
        ys = np.arange(len(rows))[::-1]
        ax.barh(ys, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
        for y, (_, v, _) in zip(ys, rows):
            ax.text(v + 1, y, f"{v:.1f}%", va="center", fontsize=8)
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=8)
        ax.set_xlim(0, max(r[1] for r in rows) * 1.18)
        ax.set_title(f"season {s[0].replace('-', '/')}, p = {s[1]}, l = {s[2]}", fontsize=9)
        ax.set_xlabel("gap to optimum (%); RL = mean of 3 seeds", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "rl_phase_value.png"), dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
