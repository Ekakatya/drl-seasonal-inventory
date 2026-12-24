"""Decomposed surrogate regression of ordering policies. Run from the project folder:
    python scripts/regression_final.py

order = b0 + sum_j b_j * s_j + g_arr * lambda_arrival + g_before * lambda_before
All policies are evaluated on the same states (those visited by the optimal policy).
"""
import os, sys
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from seasonal_inventory import *
from rl_eval import greedy_actions

L = [7, 7, 7, 7, 3, 3, 3, 3]
P, LEADS = 4, (2, 3, 4)
rows = []

for l in LEADS:
    s = Season(L, P, l)
    opt = s.optimal_actions()
    best_cost = s.average_cost(opt)
    d = simulate(s, opt, demand_path(s, 100_000, seed=7))
    q_opt, ph_all = d['order'], d['phase']
    # pipeline state at each period: stock, then orders arriving in t+1 ... t+l-1
    t = np.arange(100, len(q_opt))
    phase = ph_all[t]
    pipe = np.column_stack([d['available'][t]] + [q_opt[t - l + j] for j in range(1, l)]).astype(int)
    arrival = np.array([L[(k + l) % 8] for k in range(8)], dtype=float)
    before = np.array([np.mean([L[(k + j) % 8] for j in range(l)]) for k in range(8)])

    def features(ph, pp):
        return np.column_stack([np.ones(len(ph)), pp, arrival[ph], before[ph]])

    rule = min((base_stock_actions(s, seasonal_levels(s, z, True), cap=c)
                for z in (-.25, 0, .25) for c in (7, 8)), key=s.average_cost)
    policies = {
        'Optimal': [opt],
        'PPO': [greedy_actions(PPO.load(f'results/rl/models/ppo_s7-3_p4_l{l}_phase_seed{i}.zip', device='cpu'), s, True)
                for i in range(3)],
        'Lead-time-aware': [rule],
    }
    grid = np.indices(opt[0].shape).reshape(l, -1).T
    for name, tables in policies.items():
        fits = []
        for A in tables:
            y = np.stack(A)[(phase,) + tuple(pipe.T)].astype(float)
            X = features(phase, pipe)
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            r2 = 1 - np.var(y - X @ b) / np.var(y)
            formula = [np.clip(np.rint(features(np.full(len(grid), k), grid) @ b), 0, 20)
                       .astype(int).reshape(opt[0].shape) for k in range(8)]
            fits.append(dict(const=b[0], stock=b[1], transit=b[2:1 + l].mean(), arrival=b[-2], before=b[-1],
                             r2=r2, policy_gap=100 * (s.average_cost(A) / best_cost - 1),
                             formula_gap=100 * (s.average_cost(formula) / best_cost - 1), pipe=b[1:1 + l]))
        row = {k: np.mean([f[k] for f in fits], axis=0) for k in fits[0]}
        row.update(l=l, policy=name,
                   lo={k: min(f[k] for f in fits) for k in ('stock', 'arrival', 'before')},
                   hi={k: max(f[k] for f in fits) for k in ('stock', 'arrival', 'before')})
        rows.append(row)
        print(f'l={l} {name:16s} stock={row["stock"]:.2f} in transit={np.round(row["pipe"][1:], 2)} '
              f'arrival={row["arrival"]:.2f} before={row["before"]:.2f} const={row["const"]:.2f} '
              f'R2={row["r2"]:.2f} policy gap={row["policy_gap"]:.1f}% formula gap={row["formula_gap"]:.1f}%', flush=True)

os.makedirs('figures', exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout='constrained')
colors = {'Optimal': '#999999', 'PPO': '#0b63c5', 'Lead-time-aware': '#333333'}
titles = {'stock': 'Stock on hand', 'arrival': 'Demand at arrival', 'before': 'Demand before arrival'}
for ax, (k, title) in zip(axes, titles.items()):
    for i, (name, color) in enumerate(colors.items()):
        r = [x for x in rows if x['policy'] == name]
        v = np.array([x[k] for x in r])
        err = [v - [x['lo'][k] for x in r], np.array([x['hi'][k] for x in r]) - v]
        ax.bar(np.arange(len(LEADS)) + (i - 1) * .27, v, .27, yerr=err, capsize=3, color=color, label=name)
    ax.axhline(0, color='black', lw=.8)
    ax.set_xticks(range(len(LEADS)), [f'l = {l}' for l in LEADS])
    ax.set_title(title)
axes[0].set_ylabel('change in order per +1 unit')
fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False)
fig.savefig('figures/regression_coefficients.png', dpi=180)
