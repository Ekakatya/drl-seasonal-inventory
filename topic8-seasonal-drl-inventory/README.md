# Seasonal demand in lost-sales inventory: heuristics, exact DP and deep RL

Code for **Topic 8** of the seminar *Advanced Analytics in Operations Management (Dynamic Decision Models)*, TUM School of Management, winter semester 2026/27.
Group: Sakhobiddin Abdukhakimov, Ekaterina Babina, Turan Yusif. Supervisor: Dr. Melis Boran.

**Anchor paper:** Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve inventory management? Performance on lost sales, dual-sourcing, and multi-echelon problems. *Manufacturing & Service Operations Management*, 24(3), 1349–1368.

## Research question

To what extent can deep reinforcement learning exploit observable changes in demand, relative to season-dependent inventory heuristics and optimal dynamic programming benchmarks?

## What is in this repository

| Part | What it does | Status |
|---|---|---|
| A. Replication | Solves the paper's lost-sales model exactly (relative value iteration) and evaluates base-stock, capped base-stock and the 1- and 2-period myopic policies. All 24 optimality gaps match the paper's Figure 2 within 0.1 percentage points. | done |
| B. Seasonal extension | Adds the season phase to the state (4 high + 4 low periods, Poisson demand), solves the new MDP exactly and calibrates season-dependent heuristics in 12 settings. | done |
| C. Simulation | Runs policies on common random demand paths; simulated costs match the exact values within 0.3 %. | done |
| D. RL environment | Gymnasium environment for the same model (`src/rl_env.py`), checked against the exact model. | done |
| E. PPO and A2C | Training with Stable-Baselines3 in 4 settings × 3 seeds, every trained policy scored exactly against the optimum; PPO also trained without the phase. | done |

## The model in one paragraph

Each period the planner sees the season phase, the stock on hand and every order still in transit, and orders 0 to 20 units that arrive after a lead time of *l* periods. Demand is Poisson with the mean of the current phase (for example 7 in the high and 3 in the low season, average 5 as in the paper). Unmet demand is lost (penalty *p* = 4 or 9 per unit), leftover stock costs *h* = 1 per unit. We minimise the long-run average cost per period. With a single phase the model is exactly the paper's.

## Quick start

```bash
git clone https://github.com/beshbarmoq/topic8-seasonal-drl-inventory.git
cd topic8-seasonal-drl-inventory
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Parts A–D (exact solver, heuristics, simulation):

```bash
jupyter notebook notebooks/topic8_inventory_models.ipynb   # then "Run All", about 12 minutes
```

A check in a few seconds:

```python
import sys; sys.path.insert(0, "src")
from seasonal_inventory import Season
print(Season([5], p=4, l=2).average_cost())   # 4.3953, the paper's optimum for p = 4, l = 2
```

Part E (learning agents):

```bash
python scripts/check_env.py                              # environment vs. exact model, ~10 s
python scripts/train.py --algo ppo --p 4 --l 2 --seed 0 --steps 2000000   # one run, ~9 min on one CPU core
python scripts/run_experiments.py configs/tuning.json --parallel 2   # 12 tuning runs, ~20 min on 2 cores
python scripts/run_experiments.py configs/main.json --parallel 2     # 30 main runs, ~2 h on 2 cores
python scripts/summarize.py                              # tables in results/rl/, figures in figures/
python scripts/reevaluate.py                             # optional: re-score every saved model exactly
python scripts/policy_regression.py                      # which state inputs drive the order, ~1 min
python scripts/run_experiments.py configs/extension.json --parallel 2   # 36 extension runs, ~4 h on 2 cores
python scripts/heuristics_long_lead.py                   # seasonal rules at l = 4, ~1 h
python scripts/policy_heatmaps.py --l 4                  # heatmaps for season 7/3, p = 4, l = 4
python scripts/plot_focus_curves.py 7-3_p4_l3 7-3_p4_l4  # learning curves for the focus settings
```

`run_experiments.py` skips runs whose result file already exists, so delete `results/rl/<run>.json` to repeat a run. No GPU is needed.

## How the learning agents are set up and scored

**Environment** (`src/rl_env.py`). Same dynamics as the exact model, including the cap of 50 units on stock. The agent observes the phase as a one-hot vector (8 numbers) plus the scaled pipeline (s0/50, s1/20, …). Reward = −cost/10. Episodes last 200 periods and are truncated, not terminated, so Stable-Baselines3 bootstraps the value at the cut. Each episode starts in a random phase with a random pipeline. Without the phase (`--no-phase`) the agent sees only the pipeline.

**Scoring** (`src/rl_eval.py`). Every 100,000 steps we read the most likely order of the network in every (phase, state) pair, 8 × 1,071 states for *l* = 2 and 8 × 22,491 for *l* = 3, and evaluate that fixed policy exactly with the same solver that gives the optimum. The gap is (policy cost − optimal cost) / optimal cost. This avoids simulation noise. We also report the cost of the stochastic policy (the network samples its order) over 50,000 simulated periods.

**Network.** Hidden layers 150-120-80-20 with ReLU, as in Gijsbrechts et al. (2022). One difference: in the paper the actor and the critic share their hidden layers and have separate output heads. In Stable-Baselines3 2.x (`net_arch=dict(pi=[...], vf=[...])`) the actor and the critic are **two separate networks**; the flag `share_features_extractor=True` only shares the input flattening layer, which has no parameters. We kept the separate networks and state this in the paper.

**Hyperparameters** (chosen on season 7/3, *p* = 4, *l* = 2, seed 0, 1M steps; full grid in `results/rl/summary.md`):

| | PPO | A2C |
|---|---|---|
| Learning rate | 3·10⁻⁴ (tested 10⁻⁴, 3·10⁻⁴, 10⁻³) | 3·10⁻⁴ (tested 10⁻⁴, 3·10⁻⁴, 7·10⁻⁴) |
| Entropy coefficient | 0 (tested 0, 0.001) | 0 (tested 0, 0.001) |
| Parallel environments | 8 | 8 |
| Rollout length per env | 256 | 20 |
| Batch size / epochs | 256 / 10 | – |
| Discount γ / GAE λ | 0.99 / 0.95 | 0.99 / 1.0 |
| Clip range / value coef. / max grad norm | 0.2 / 0.5 / 0.5 | – / 0.25 / 0.5 |
| Training steps (main runs) | 2,000,000 | 2,000,000 |

## Key results

Season 7/3 (mean demand 7 for four periods, then 3 for four periods), gap to the exact optimum in %. Learning agents: mean ± standard deviation over 3 seeds, range in brackets.

| *p* | *l* | Paper's base-stock | Best constant order | Lead-time-aware rule, capped | Myopic 2-period | **PPO** | A2C | PPO without phase |
|---|---|---|---|---|---|---|---|---|
| 4 | 2 | 64.5 | 48.0 | 3.8 | 0.4 | **3.9 ± 0.1** (3.8–4.0) | 15.6 ± 11.2 (8.6–28.6) | 46.9 ± 1.5 (45.2–48.0) |
| 4 | 3 | 85.8 | 41.4 | 5.5 | 1.0 | **3.6 ± 2.1** (1.5–5.7) | 17.3 ± 20.9 (4.0–41.4) | 41.4 ± 0.0 (41.4–41.4) |
| 9 | 2 | 65.4 | 89.4 | 2.6 | 0.3 | **5.7 ± 3.1** (3.6–9.2) | 14.7 ± 5.9 (9.7–21.2) | – |
| 9 | 3 | 77.4 | 76.7 | 4.0 | 0.8 | **3.6 ± 1.4** (2.8–5.3) | 14.4 ± 9.4 (4.7–23.5) | – |

What we read from this:

- **PPO learns a good seasonal policy.** With the phase in the state it ends 1.5–9.2 % above the optimum. With lead time 3 it beats the capped lead-time-aware rule on average (3.6 % vs. 5.5 % and 4.0 %); with lead time 2 it is about as good (*p* = 4) or worse (*p* = 9, pulled up by one seed at 9.2 %).
- **It does not reach the 2-period myopic policy** (0.3–1.0 %). That policy computes expected costs from the known demand model; PPO only sees sampled demand.
- **The phase is the key input.** Without it, PPO settles on ordering a constant 4 units every period in 4 of 6 runs, which is exactly the best constant-order policy (41–48 %). That is better than the paper's single base-stock level (64.5 % and 85.8 %) but about 40 percentage points worse than PPO with the phase.
- **A2C is much less reliable.** Mean gaps of 14–17 % with a wide spread between seeds; one seed (*p* = 4, *l* = 3) also collapsed to the constant order of 4.
- **The greedy policy is slightly better than the sampled one.** For PPO the stochastic policy costs 0.5–0.7 percentage points more on average (`results/rl/summary.md`).

**What did PPO learn? A regression study** (`scripts/policy_regression.py`, Dr. Boran's suggestion). We run each policy for 100,000 periods and regress the order on the visited states. Full table: `results/rl/policy_regression.md`.

- The phase is the input that matters most: leaving it out lowers R² by 0.46–0.65. The inventory position alone explains almost nothing (R² ≤ 0.06).
- A simple structure, "phase-specific intercept minus *b* × inventory position", explains 97 % of the optimal policy's orders and 88–94 % of PPO's.
- The slope *b* shows how strongly a policy reacts to a shortfall in the pipeline: the base-stock rule refills 91–93 % of it, the optimal policy 36–57 %, PPO 20–34 %. PPO learned that a damped response is right, but damps a bit too much.
- PPO, like the optimum, switches its orders *l* periods before the season changes (`figures/rl_policy_orders.png`).

Figures: `figures/rl_learning_curves.png` (gap during training, all seeds) and `figures/rl_phase_value.png` (all policies side by side for *p* = 4).

Results of the heuristics in all 12 seasonal settings are in `results/B_seasonal_gaps_12_settings.txt`.


## Extension after the consultation (22 December 2026)

Following Dr. Boran's feedback we added 36 runs (`configs/extension.json`) and the lead time 4 heuristics:

- **Milder (6/4) and stronger (8/2) season** with PPO and A2C at p = 4, l = 3, and all three seasons at **l = 4**. The exact optimum at l = 4 (8 × 472,311 states) takes about 5 seconds, so every trained policy is still scored exactly.
- **PPO without the phase at l = 4**, and a **discount factor check** (PPO with γ = 0.999 at 7/3, p = 4, l = 3).
- **Heatmaps** of the optimal, PPO and lead-time-aware policies (`scripts/policy_heatmaps.py`, figures `heatmap_*`).

Gap to the optimum in %, p = 4, learning agents mean of 3 seeds:

| Season | l | Paper's base-stock | Lead-time-aware rule, capped | Myopic 2 | PPO | A2C |
|---|---|---|---|---|---|---|
| 6/4 | 3 | 27.7 | 4.1 | 0.9 | 4.3 | 13.8 |
| 7/3 | 3 | 85.8 | 5.5 | 1.0 | 3.6 | 17.3 |
| 8/2 | 3 | 169.8 | 5.2 | 1.7 | 5.2 | 16.7 |
| 6/4 | 4 | 28.7 | 5.5 | 1.7 | 3.7 | 11.2 |
| 7/3 | 4 | 77.2 | 6.9 | 1.9 | 2.8 | 20.4 |
| 8/2 | 4 | 139.6 | 7.5 | 2.4 | 2.8 | 8.6 |

- **The longer the lead time, the more PPO pays off.** The seasonal rule's gap grows with the lead time (2.9–4.7% at l = 2, 4.1–5.5% at l = 3, 5.5–7.5% at l = 4); PPO's does not. At l = 4 PPO beats the rule in all three seasons, at l = 3 only in 7/3, at l = 2 not at all. We therefore use season 7/3, p = 4, l = 4 as the focus setting.
- **The phase stays the key input:** without it PPO is 30–37% off at l = 4 (mean 34.6%).
- **γ = 0.999 made PPO worse** (mean 13.2% vs. 3.6%, one seed at 26.1%): with a 1,000-period horizon the value estimates are noisier. We keep γ = 0.99.
- **Heatmaps:** all three policies switch their orders l periods before the season changes. The rule refills every shortfall in the pipeline fully (orders up to 14 units); the optimum caps and smooths; PPO orders even more evenly and relies mostly on the phase.

Seasonal rules at l = 4: `results/B_seasonal_gaps_l4.txt` (`scripts/heuristics_long_lead.py`, about 1 hour).

## Repository structure

```
notebooks/topic8_inventory_models.ipynb   parts A-D, with outputs
src/seasonal_inventory.py                 exact solver (relative value iteration), heuristics, simulation
src/rl_env.py                             Gymnasium environment
src/rl_eval.py                            reads a trained network's policy and scores it exactly
scripts/check_env.py                      environment checks
scripts/train.py                          trains one PPO or A2C agent
scripts/run_experiments.py                runs every job of a config file
scripts/summarize.py                      result tables and figures
scripts/reevaluate.py                     re-scores all saved models
scripts/policy_regression.py              regression of the order on the state (interpretability)
scripts/policy_heatmaps.py                heatmaps of the optimal, PPO and rule policies
scripts/heuristics_long_lead.py           seasonal rules and optimum at lead time 4
scripts/plot_focus_curves.py              learning curves for chosen settings
configs/tuning.json, main.json, extension.json   the experiments we ran
results/                                  tables of parts A-C
results/rl/                               one JSON per training run (learning curve, gaps, settings),
                                          summary.md / summary.csv, trained models in models/
figures/                                  figures used in the presentation
requirements.txt
```

## Software

Python 3.13, NumPy 2, PyTorch 2.16 (CPU), Gymnasium 1.4, Stable-Baselines3 2.9. Each run uses one CPU thread (`--threads 1`); all runs were done on a 2-core machine without a GPU. Seeds are fixed per run, but PyTorch does not guarantee bit-identical results across machines, so repeated runs can differ slightly.

## Use of AI tools

We used AI assistants (as allowed in the seminar) to help write and check code and to structure our material. Every result was checked against the paper and by the sanity checks in the notebook and in `scripts/check_env.py`. The tools, their purpose and how we verified their output are listed in the declaration of AI-assisted work in our seminar paper.

## License

MIT, see `LICENSE`.
