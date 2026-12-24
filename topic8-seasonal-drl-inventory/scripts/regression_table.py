"""Econometric-style regression tables: order quantity on the state, one column per method.

    python scripts/regression_table.py                   # each policy on the states it visits itself
    python scripts/regression_table.py --common-states   # all policies on the states of the optimal policy

Panel A:  q = c + sum_{phi=1..7} d_phi * 1[phase = phi] + b * IP + e
Panel B:  q = c + sum_{phi=1..7} d_phi * 1[phase = phi] + b0*s0 + b1*s1 (+ ...) + e

OLS; standard errors clustered by blocks of 10 demand cycles (80 periods), because the states are a
time series. PPO and A2C pool the 3 seeds with seed fixed effects; a block of the common demand path is one cluster for all seeds.
Writes results/rl/regression/tables[_common].tex, .md and per_seed[_common].csv.
"""
import argparse
import csv
import os
import sys

import numpy as np
import statsmodels.api as sm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from stable_baselines3 import A2C, PPO  # noqa: E402
from heuristics_long_lead import search  # noqa: E402
from policy_regression import LAMS, PERIODS, RL, visited  # noqa: E402
from rl_eval import greedy_actions  # noqa: E402
from seasonal_inventory import (Season, base_stock_actions, demand_path, myopic_actions,  # noqa: E402
                                seasonal_levels)

SETTINGS = [(4, 2), (4, 3), (4, 4), (9, 2), (9, 3)]
METHODS = ["Optimal", "Myopic-2", "LT-aware capped", "Base-stock", "PPO", "A2C"]
OUT = os.path.join(RL, "regression")


def policies(season, p, l):
    """{method: [action tables]} and {method: gap to the optimum in %}."""
    cost = season.average_cost
    opt = season.optimal_actions()
    base = (l + 1) * 5
    level = search(lambda S: cost(base_stock_actions(season, [S] * 8)), list(range(base - 4, base + 16)), 2)[1]
    zs = [round(-1 + 0.1 * i, 2) for i in range(41)]
    z0 = search(lambda z: cost(base_stock_actions(season, seasonal_levels(season, z, True))), zs, 4)[1]
    capped = []
    for z in (z0, round(z0 + 0.2, 2), round(z0 + 0.4, 2)):
        levels = seasonal_levels(season, z, True)
        c, cap = search(lambda c: cost(base_stock_actions(season, levels, c)), list(range(4, 15)), 2)
        capped.append((c, cap, levels))
    _, cap, levels = min(capped)
    pols = {"Optimal": [opt], "Myopic-2": [myopic_actions(season, 2)],
            "LT-aware capped": [base_stock_actions(season, levels, cap)],
            "Base-stock": [base_stock_actions(season, [level] * 8)]}
    for name, cls in (("PPO", PPO), ("A2C", A2C)):
        paths = [os.path.join(RL, "models", f"{name.lower()}_s7-3_p{p}_l{l}_phase_seed{i}.zip") for i in range(3)]
        pols[name] = [greedy_actions(cls.load(path, device="cpu"), season, True)
                      for path in paths if os.path.exists(path)]
    best = cost(opt)
    gaps = {m: float(np.mean([100 * (cost(a) / best - 1) for a in acts])) for m, acts in pols.items()}
    return pols, gaps


def design(data, l, spec):
    phase, pipe = data[:, 0], data[:, 1:1 + l].astype(float)
    cols = [np.ones(len(data))] + [(phase == k).astype(float) for k in range(1, 8)]
    names = ["const"] + [f"phase{k}" for k in range(1, 8)]
    if spec == "ip":
        cols.append(pipe.sum(axis=1))
        names.append("ip")
    else:
        cols += list(pipe.T)
        names += [f"s{j}" for j in range(l)]
    return np.column_stack(cols), names


def seed_effects(datasets):
    """Seed fixed effects, centred so that the constant is the average over seeds (empty for one seed)."""
    n = len(datasets)
    which = np.repeat(np.arange(n), [len(d) for d in datasets])
    return np.column_stack([(which == i) - 1 / n for i in range(n)])[:, 1:]


def fit(datasets, l, spec):
    """Pooled OLS over the seeds with cluster-robust covariance."""
    data = np.vstack(datasets)
    groups = np.concatenate([np.arange(len(d)) // 80 for d in datasets])
    X, names = design(data, l, spec)
    X = np.column_stack([X, seed_effects(datasets)])      # appended last, not reported
    y = data[:, -1].astype(float)
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return res, names


def wald(res, R):
    return float(res.wald_test(R, use_f=True, scalar=True).pvalue)


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def exact(res):
    """The rule is an identity in these regressors (no residual): inference is meaningless."""
    return res.rsquared > 1 - 1e-9


def num(x):
    return f"{0.0 if abs(x) < 5e-4 else x:.3f}"


def build(p, l, common):
    season = Season(LAMS, p, l)
    demands = demand_path(season, PERIODS, seed=7)
    pols, gaps = policies(season, p, l)
    ref = visited(season, pols["Optimal"][0], demands)
    methods = [m for m in METHODS if pols[m]]
    data, per_seed, constant = {}, [], []
    for m in methods:
        data[m] = []
        for i, acts in enumerate(pols[m]):
            if common:                                   # same states, this policy's orders
                d = ref.copy()
                d[:, -1] = np.stack(acts)[(ref[:, 0],) + tuple(ref[:, 1:1 + l].T)]
            else:
                d = visited(season, acts, demands)
            data[m].append(d)
            if d[:, -1].std() == 0:
                constant.append(f"{m} seed {i} orders a constant {d[0, -1]}")
            for spec in ("ip", "pipe") if d[:, -1].std() > 0 else ():      # nothing to fit if constant
                res, names = fit([d], l, spec)
                per_seed += [[p, l, m, i, spec, n, b, se, pv, res.rsquared]
                             for n, b, se, pv in zip(names, res.params, res.bse, res.pvalues)]

    panels = []
    for title, spec in (("Panel A: inventory position", "ip"), ("Panel B: pipeline positions separately", "pipe")):
        fits = [fit(data[m], l, spec) for m in methods]
        names = fits[0][1]
        labels = {"const": "Constant (phase 0)", "ip": "Inventory position",
                  **{f"phase{k}": f"Phase {k}" for k in range(1, 8)},
                  **{f"s{j}": f"s{j}" for j in range(l)}}
        rows = []
        for i, n in enumerate(names):
            rows.append((labels[n], [num(r.params[i]) + ("" if exact(r) else stars(r.pvalues[i])) for r, _ in fits]))
            rows.append(("", ["–" if exact(r) else f"({r.bse[i]:.3f})" for r, _ in fits]))
        stats = [("R²", [f"{r.rsquared:.3f}" for r, _ in fits]),
                 ("Adj. R²", [f"{r.rsquared_adj:.3f}" for r, _ in fits]),
                 ("p-value: all phase dummies = 0",
                  ["–" if exact(r) else pfmt(wald(r, np.eye(len(r.params))[1:8])) for r, _ in fits])]
        if spec == "pipe":
            tests = []
            for r, _ in fits:
                R = np.zeros((l - 1, len(r.params)))
                for j in range(l - 1):
                    R[j, 8], R[j, 9 + j] = 1, -1
                tests.append("–" if exact(r) else pfmt(wald(r, R)))
            stats.append(("p-value: equal pipeline slopes", tests))
        if spec == "ip":                     # M1: inventory position alone, no season
            m1 = []
            for m in methods:
                d = np.vstack(data[m])
                X = sm.add_constant(np.column_stack([d[:, 1:1 + l].sum(axis=1), seed_effects(data[m])]).astype(float))
                m1.append(f"{sm.OLS(d[:, -1].astype(float), X).fit().rsquared:.3f}")
            stats.insert(2, ("R² without phase dummies", m1))
        panels.append((title, rows, stats))
    bottom = [("Observations", [f"{sum(map(len, data[m])):,}" for m in methods]),
              ("Seeds", [str(len(data[m])) for m in methods]),
              ("Gap to optimum, %", [f"{gaps[m]:.1f}" for m in methods])]
    return methods, panels, bottom, constant, per_seed


def note(common, constant):
    states = "states visited by the optimal policy" if common else "states visited by each policy itself"
    text = (f"Dependent variable: order quantity. Sample: {states}, simulated demand, warm-up dropped. "
            "OLS; standard errors in parentheses, clustered by blocks of 80 periods. "
            "*** p<0.01, ** p<0.05, * p<0.1. PPO and A2C: 3 seeds pooled with seed fixed effects, greedy policy. "
            "A dash marks an exact identity (R² = 1), where standard errors and tests do not apply.")
    if constant:
        text += " Note: " + "; ".join(constant) + "."
    return text


def markdown(title, methods, panels, bottom, text):
    head = "| | " + " | ".join(f"({i + 1}) {m}" for i, m in enumerate(methods)) + " |"
    out = [f"## {title}", "", head, "|---" * (len(methods) + 1) + "|"]
    line = lambda label, vals: f"| {label} | " + " | ".join(v.replace("*", "\\*") for v in vals) + " |"
    for name, rows, stats in panels:
        out.append(line(f"**{name}**".replace("*", "*"), [""] * len(methods)))
        out += [line(*row) for row in rows + stats]
    out += [line(*row) for row in bottom]
    return "\n".join(out + ["", text.replace("*", "\\*"), ""])


def latex(title, methods, panels, bottom, text):
    def tex(s):
        s = s.replace("%", r"\%").replace("R²", "$R^2$").replace("<", "$<$")
        stars_ = len(s) - len(s.rstrip("*"))
        return s.rstrip("*") + (f"$^{{{'*' * stars_}}}$" if stars_ else "")

    n = len(methods)
    line = lambda label, vals: tex(label) + " & " + " & ".join(map(tex, vals)) + r" \\"
    out = [r"\begin{table}[p]\centering\footnotesize", rf"\caption{{{title}}}",
           rf"\begin{{tabular}}{{l*{{{n}}}{{c}}}}", r"\toprule",
           " & " + " & ".join(f"({i + 1})" for i in range(n)) + r" \\",
           " & " + " & ".join(methods) + r" \\", r"\midrule"]
    for name, rows, stats in panels:
        out.append(rf"\multicolumn{{{n + 1}}}{{l}}{{\textit{{{name}}}}} \\")
        out += [line(*row) for row in rows] + [r"\addlinespace"]
        out += [line(*row) for row in stats] + [r"\midrule"]
    out += [line(*row) for row in bottom]
    safe = text.replace("<", "$<$").replace("R²", "$R^2$")
    out += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
            rf"\parbox{{0.95\linewidth}}{{\scriptsize {safe}}}", r"\end{table}", r"\clearpage"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--common-states", action="store_true")
    common = ap.parse_args().common_states
    suffix = "_common" if common else ""
    os.makedirs(OUT, exist_ok=True)
    md, tx, seeds = [], [], []
    for p, l in SETTINGS:
        methods, panels, bottom, constant, per_seed = build(p, l, common)
        title = f"Order policy regressions, season 7/3, p = {p}, l = {l}"
        md.append(markdown(title, methods, panels, bottom, note(common, constant)))
        tx.append(latex(title, methods, panels, bottom, note(common, constant)))
        seeds += per_seed
        print(f"done p={p} l={l}", bottom[-1][1], flush=True)
    preamble = (r"\documentclass[10pt]{article}" "\n" r"\usepackage[margin=1.5cm]{geometry}" "\n"
                r"\usepackage{booktabs}" "\n" r"\begin{document}" "\n")
    open(os.path.join(OUT, f"tables{suffix}.tex"), "w", encoding="utf-8").write(preamble + "\n".join(tx) + "\n\\end{document}\n")
    open(os.path.join(OUT, f"tables{suffix}.md"), "w", encoding="utf-8").write("\n".join(md))
    with open(os.path.join(OUT, f"per_seed{suffix}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["p", "l", "method", "seed", "spec", "term", "coef", "std_err", "p_value", "r2"])
        w.writerows(seeds)


if __name__ == "__main__":
    main()
