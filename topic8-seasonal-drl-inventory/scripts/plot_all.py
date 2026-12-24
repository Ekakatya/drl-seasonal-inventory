"""Builds the sensitivity graphs from results/. Run from the project folder:
    python scripts/plot_all.py
Missing runs are skipped and listed, so it can be run while training is still going.
"""
import glob, json, os, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = 'figures/sensitivity'
os.makedirs(OUT, exist_ok=True)

def key(lams, p, l):
    if isinstance(lams, str):
        lams = lams.split(',')
    return tuple(float(x) for x in lams), float(p), int(l)

def season(hi=7, lo=3, half=4):
    return [hi] * half + [lo] * half

# ---------- load results ----------
H = {}   # heuristics and optimum
if os.path.exists('results/sensitivity_heuristics.json'):
    for r in json.load(open('results/sensitivity_heuristics.json')):
        H[key(r['lams'], r['p'], r['l'])] = r
else:
    print('Run scripts/sensitivity_heuristics.py first.')
# l = 4 base case comes from the existing table
if os.path.exists('results/B_seasonal_gaps_l4.txt'):
    for line in open('results/B_seasonal_gaps_l4.txt', encoding='utf-8'):
        if line.startswith('7/3'):
            opt = float(line.split()[3])
            g = [float(x) for x in re.findall(r'([\d.]+)%', line)]
            H[key(season(), 4, 4)] = dict(optimum=opt, one_level_capped=g[1], LT_capped=g[5], myopic2=g[6])

PPO = {}   # main-setting PPO runs with the phase (tuning runs are excluded by the file name)
for f in glob.glob('results/rl/*.json'):
    if re.fullmatch(r'ppo_s\d-\d_p\d+_l\d_phase_seed\d(_len\d+)?\.json', os.path.basename(f)):
        r = json.load(open(f))
        PPO.setdefault(key(r['lams'], r['p'], r['l']), []).append(r)

FACTORS = [   # file name, x label, x tick labels, settings
    ('penalty', 'penalty cost p', [2, 4, 6, 8, 10, 12], [key(season(), p, 2) for p in (2, 4, 6, 8, 10, 12)]),
    ('lead_time', 'lead time l', [1, 2, 3, 4], [key(season(), 4, l) for l in (1, 2, 3, 4)]),
    ('swing', 'mean demand high/low', ['5/5', '6/4', '7/3', '8/2', '9/1'],
     [key(season(h, 10 - h), 4, 2) for h in (5, 6, 7, 8, 9)]),
    ('season_length', 'season length (high + low)', ['2+2', '4+4', '6+6', '8+8'],
     [key(season(half=n), 4, 2) for n in (2, 4, 6, 8)]),
]
STYLE = {'PPO': ('#0b63c5', 'o', '-'), 'Lead-time-aware, capped': ('#333333', '^', '--'),
         'Myopic-2': ('#2a9d5c', 'D', ':'), 'One level all year, capped': ('#b03a2e', 's', '-.'),
         'Optimum': ('#999999', None, '-')}

def line(ax, name, y, yerr=None):
    color, marker, ls = STYLE[name]
    ax.errorbar(range(len(y)), y, yerr=yerr, label=name, color=color, marker=marker, ls=ls, lw=2, capsize=4)

def heur(settings, field):
    return [H.get(s, {}).get(field, np.nan) for s in settings]

def ppo(settings, field):
    """Mean over seeds, with bars from the lowest to the highest seed."""
    mean, low, high = [], [], []
    for s in settings:
        v = [r[field] for r in PPO.get(s, [])]
        m = np.mean(v) if v else np.nan
        mean.append(m)
        low.append(m - min(v) if v else 0)
        high.append(max(v) - m if v else 0)
    return mean, [low, high]

def figure(filename, ylabel, draw):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout='constrained')
    for ax, (name, xlabel, ticks, settings) in zip(axes.flat, FACTORS):
        draw(ax, settings)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.3)
    handles = {}
    for ax in axes.flat:
        handles.update({lab: h for h, lab in zip(*ax.get_legend_handles_labels())})
    fig.legend(handles.values(), handles.keys(), loc='outside lower center', ncol=4, frameon=False)
    fig.savefig(f'{OUT}/{filename}.png', dpi=180)
    plt.close(fig)

# ---------- 1. main graph: optimality gap ----------
def gap(ax, s):
    line(ax, 'PPO', *ppo(s, 'final_gap_pct'))
    line(ax, 'Lead-time-aware, capped', heur(s, 'LT_capped'))
    line(ax, 'Myopic-2', heur(s, 'myopic2'))
figure('gap', 'gap to optimum (%)', gap)

# ---------- 2. appendix: average cost per period ----------
def cost(ax, s):
    opt = np.array(heur(s, 'optimum'), dtype=float)
    line(ax, 'Optimum', opt)
    line(ax, 'PPO', *ppo(s, 'final_cost'))
    line(ax, 'Lead-time-aware, capped', opt * (1 + np.array(heur(s, 'LT_capped')) / 100))
    line(ax, 'Myopic-2', opt * (1 + np.array(heur(s, 'myopic2')) / 100))
figure('cost', 'average cost per period', cost)

# ---------- 3. value of adaptability ----------
def adapt(ax, s):
    line(ax, 'One level all year, capped', heur(s, 'one_level_capped'))
    line(ax, 'Lead-time-aware, capped', heur(s, 'LT_capped'))
figure('adaptability', 'gap to optimum (%)', adapt)

# ---------- 4. long lead times: PPO relative to the rule (simulation) ----------
long = {}
for f in glob.glob('results/long/*.json'):
    r = json.load(open(f))
    if key(r['lams'], r['p'], 2) == key(season(), 4, 2):
        long.setdefault(r['l'], []).append(r['ppo_vs_rule_pct'])
if long:
    ls = sorted(long)
    mean = np.array([np.mean(long[l]) for l in ls])
    bars = [mean - [min(long[l]) for l in ls], np.array([max(long[l]) for l in ls]) - mean]
    fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
    ax.errorbar(ls, mean, yerr=bars, marker='o', capsize=4, lw=2, color=STYLE['PPO'][0])
    ax.axhline(0, color='black', ls='--', lw=1)
    ax.set_xticks(ls)
    ax.set_xlabel('lead time l')
    ax.set_ylabel('PPO cost vs. lead-time-aware rule (%)\nbelow 0 = PPO is cheaper')
    ax.grid(axis='y', alpha=.3)
    fig.savefig(f'{OUT}/long_lead_time.png', dpi=180)
    plt.close(fig)

# ---------- report what is missing ----------
for name, _, ticks, settings in FACTORS:
    for tick, s in zip(ticks, settings):
        n = len(PPO.get(s, []))
        if n < 3 or s not in H:
            print(f'{name} = {tick}: PPO seeds {n}/3, heuristics {"ok" if s in H else "missing"}')
print('Figures saved in', OUT)
