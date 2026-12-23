"""Seasonal heuristics and the exact optimum for lead time 4 (season 6/4, 7/3, 8/2; penalty p = 4).

    python scripts/heuristics_long_lead.py

Same policies as the 12-setting table in the notebook (results/B_seasonal_gaps_12_settings.txt), but each
exact evaluation takes about 5 seconds at l = 4 (8 x 472,311 states), so the parameter grids are searched
coarse-to-fine instead of in full, and the phase-tuned rule is left out (at l = 2, 3 it was never more than
0.4 points better than the lead-time-aware rule). Writes results/B_seasonal_gaps_l4.txt and .json.
"""

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from seasonal_inventory import Season, base_stock_actions, myopic_actions, seasonal_levels  # noqa: E402


def search(cost_of, grid, coarse=3):
    """Minimise cost_of over a sorted 1-D grid: every `coarse`-th point first, then the neighbours of the best."""
    seen = {}

    def f(i):
        if i not in seen:
            seen[i] = cost_of(grid[i])
        return seen[i]

    for i in range(0, len(grid), coarse):
        f(i)
    best = min(seen, key=seen.get)
    for i in range(max(best - coarse + 1, 0), min(best + coarse, len(grid))):
        f(i)
    best = min(seen, key=seen.get)
    return seen[best], grid[best]


def run(high, low, p, l):
    s = Season([high] * 4 + [low] * 4, p, l)
    opt = s.average_cost()
    z_grid = [round(-1 + 0.1 * i, 2) for i in range(41)]
    caps = list(range(4, 15))
    base = (l + 1) * 5
    r = {}
    r["static"] = search(lambda S: s.average_cost(base_stock_actions(s, [S] * 8)), list(range(base - 4, base + 16)), 2)
    S0 = r["static"][1]
    r["st.cap"] = min((search(lambda c: s.average_cost(base_stock_actions(s, [S] * 8, c)), caps, 2)[0], (S, None))
                      for S in (S0, S0 + 2, S0 + 4))
    for aware, name in ((False, "naive"), (True, "LT-aw")):
        r[name] = search(lambda z: s.average_cost(base_stock_actions(s, seasonal_levels(s, z, aware))), z_grid, 4)
        z0 = r[name][1]
        cap_name = "nv.cap" if not aware else "LT.cap"
        r[cap_name] = min(search(lambda c: s.average_cost(base_stock_actions(s, seasonal_levels(s, z, aware), c)), caps, 2)
                          + (z,) for z in (z0, round(z0 + 0.2, 2), round(z0 + 0.4, 2)))
    r["myop2"] = (s.average_cost(myopic_actions(s, 2)), None)
    return opt, {k: 100 * (v[0] / opt - 1) for k, v in r.items()}


if __name__ == "__main__":
    t0 = time.time()
    cols = ["static", "st.cap", "naive", "nv.cap", "LT-aw", "LT.cap", "myop2"]
    lines = ["Gap to the exact optimum in %, lead time l = 4, penalty p = 4 (coarse-to-fine parameter search).",
             "Columns as in B_seasonal_gaps_12_settings.txt; the phase-tuned rule is not computed here.", "",
             f"{'swing':>6} {'p':>2} {'l':>2} {'optimum':>8} | " + " ".join(f"{c:>7}" for c in cols)]
    out = {}
    for high, low in ((6, 4), (7, 3), (8, 2)):
        opt, gaps = run(high, low, 4, 4)
        out[f"{high}-{low}"] = {"optimum": opt, **gaps}
        lines.append(f"{high}/{low:<4} {4:>2} {4:>2} {opt:8.2f} | " + " ".join(f"{gaps[c]:6.1f}%" for c in cols))
        print(lines[-1], flush=True)
    lines.append(f"\nDone in {(time.time() - t0) / 60:.1f} min.")
    open(os.path.join(ROOT, "results", "B_seasonal_gaps_l4.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(ROOT, "results", "B_seasonal_gaps_l4.json"), "w"), indent=1)
