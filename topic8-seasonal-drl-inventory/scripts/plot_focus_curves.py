"""Learning curves for a few chosen settings, larger than the all-settings figure (for slides).

    python scripts/plot_focus_curves.py 7-3_p4_l3 7-3_p4_l4

Each argument is season_p_l. Writes figures/rl_learning_curves_focus.png.
"""

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from summarize import heuristics  # noqa: E402


def main(settings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    heur = heuristics()
    fig, axes = plt.subplots(1, len(settings), figsize=(5.2 * len(settings), 3.4), sharey=True, squeeze=False)
    for ax, st in zip(axes[0], settings):
        swing, p, l = st.split("_")
        p, l = int(p[1:]), int(l[1:])
        for algo, col, lab in (("ppo", "#0065BD", "PPO"), ("a2c", "#E37222", "A2C")):
            files = sorted(glob.glob(os.path.join(ROOT, "results", "rl", f"{algo}_s{swing}_p{p}_l{l}_phase_seed?.json")))
            for i, f in enumerate(files):
                r = json.load(open(f))
                ax.plot([c["steps"] / 1e6 for c in r["curve"]], [c["gap_pct"] for c in r["curve"]],
                        color=col, lw=1.5, alpha=0.85, label=lab if i == 0 else None)
        h = heur.get((swing, p, l), {})
        if "LT.cap" in h:
            ax.axhline(h["LT.cap"], color="#003359", ls="--", lw=1.2, label="lead-time-aware rule, capped")
        ax.set_title(f"season {swing.replace('-', '/')}, p = {p}, l = {l}")
        ax.set_ylim(0, 30)
        ax.set_xlabel("training periods (millions)")
        ax.grid(axis="y", color="#E0E0E0", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("gap to optimum (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(ROOT, "figures", "rl_learning_curves_focus.png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1:] or ["7-3_p4_l3", "7-3_p4_l4"])
