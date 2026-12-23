"""Lost-sales inventory with a seasonal demand cycle: exact solver, heuristics,
simulation and an environment for reinforcement learning.

Extracted from notebooks/topic8_inventory_models.ipynb so the same code can be
imported by the training scripts. K = 1 phase is the stationary model of
Gijsbrechts et al. (2022).
"""


import math
import time

import numpy as np

H = 1.0        # holding cost per unit left at the end of a period
D_MAX = 30     # Poisson demand is cut at 30 (the tiny tail above is folded into 30)
Q_MAX = 20     # largest order quantity, as in the paper
S_MAX = 50     # cap on units on hand; never binding in practice


def poisson(lam):
    """Poisson probabilities for d = 0..D_MAX."""
    probs = np.array([math.exp(-lam) * lam**d / math.factorial(d) for d in range(D_MAX + 1)])
    probs[-1] += 1.0 - probs.sum()
    return probs


def phase_model(lam, p):
    """For demand with mean lam:
       cost[s0]        expected cost of one period when s0 units are available
       P[s0, s1, x]    probability that next period's s0 equals x, given today's s0 and the order s1 arriving next."""
    probs = poisson(lam)
    d = np.arange(D_MAX + 1)
    xs = np.arange(S_MAX + 1)
    expected_left = np.array([(probs * np.maximum(x - d, 0)).sum() for x in xs])
    expected_lost = np.array([(probs * np.maximum(d - x, 0)).sum() for x in xs])
    cost = H * expected_left + p * expected_lost
    P = np.zeros((S_MAX + 1, Q_MAX + 1, S_MAX + 1))
    for s0 in xs:
        left_over = np.maximum(s0 - d, 0)                     # what survives this period's demand
        for s1 in range(Q_MAX + 1):
            np.add.at(P[s0, s1], np.minimum(left_over + s1, S_MAX), probs)
    return cost, P


def expected_next_value(V, P):
    """EV[s0, s1, ..., s_{l-1}, q] = E[ V(next pipeline state) ] for every current state and every order q.
    Next state = (new s0, s2, ..., s_{l-1}, q); only the new s0 is random."""
    n = V.shape[0]
    EV = np.tensordot(P, V.reshape(n, -1), axes=([2], [0]))
    return EV.reshape(P.shape[0], P.shape[1], *V.shape[1:])


def state_shape(l):
    """Pipeline part of the state: s0 in 0..S_MAX, then l-1 open orders in 0..Q_MAX."""
    return (S_MAX + 1,) + (Q_MAX + 1,) * (l - 1)


class Season:
    """Lost-sales inventory with K demand phases that repeat in a fixed cycle.
    K = 1 is the stationary model of the anchor paper."""

    def __init__(self, lams, p, l):
        self.lams, self.p, self.l, self.K = list(lams), p, l, len(lams)
        self.models = [phase_model(lam, p) for lam in self.lams]
        grids = np.meshgrid(*[np.arange(n) for n in state_shape(l)], indexing="ij")
        self.ip = sum(grids)            # inventory position = stock + all open orders, for every state

    def cost(self, k):
        return self.models[k][0].reshape((S_MAX + 1,) + (1,) * (self.l - 1))

    def _iterate(self, actions=None, tol=1e-7, max_cycles=5000):
        """Relative value iteration over whole cycles. One iteration sweeps backwards through all K phases."""
        V0 = np.zeros(state_shape(self.l))
        best = [None] * self.K
        for _ in range(max_cycles):
            W = V0
            for k in reversed(range(self.K)):
                EV = expected_next_value(W, self.models[k][1])
                if actions is None:
                    best[k] = EV.argmin(axis=-1)                    # best order in every state (Bellman)
                    W = self.cost(k) + EV.min(axis=-1)
                else:
                    W = self.cost(k) + np.take_along_axis(EV, actions[k][..., None], axis=-1)[..., 0]
            diff = W - V0
            V0 = W - W.flat[0]                                      # keep values relative to one state
            if diff.max() - diff.min() < tol:                       # same change everywhere = converged
                break
        g = 0.5 * (diff.max() + diff.min()) / self.K               # change per cycle / K = cost per period
        return g, best

    def average_cost(self, actions=None):
        """Without actions: optimal average cost per period. With actions: exact cost of that fixed policy."""
        return self._iterate(actions)[0]

    def optimal_actions(self):
        return self._iterate()[1]


def base_stock_actions(season, levels, cap=None):
    """Order up to levels[k] in phase k; with a cap, never more than cap units at once."""
    acts = []
    for k in range(season.K):
        q = np.maximum(levels[k] - season.ip, 0)
        if cap is not None:
            q = np.minimum(q, cap)
        acts.append(q.clip(0, Q_MAX).astype(int))
    return acts


def seasonal_levels(season, z, lead_time_aware):
    """Order-up-to level mu + z*sqrt(mu) per phase.
    naive:            mu = (l+1) * demand of the current phase
    lead-time-aware:  mu = demand of the current phase and the next l phases (until the order arrives)"""
    levels = []
    for k in range(season.K):
        if lead_time_aware:
            mu = sum(season.lams[(k + j) % season.K] for j in range(season.l + 1))
        else:
            mu = (season.l + 1) * season.lams[k]
        levels.append(int(round(mu + z * math.sqrt(mu))))
    return levels


def myopic_actions(season, periods):
    """Myopic policies (Zipkin 2008a) with phase-specific demand.
    periods = 1: minimise the expected cost in the period the order arrives (t + l).
    periods = 2: add the best myopic cost of the next order as well."""
    K, l = season.K, season.l
    Q1 = []
    for k in range(K):
        G = np.broadcast_to(season.cost((k + l) % K), state_shape(l)).copy()
        for j in range(l - 1, 0, -1):                              # later orders do not arrive before t + l
            G = expected_next_value(G, season.models[(k + j) % K][1])[..., 0]
        Q1.append(expected_next_value(G, season.models[k][1]))
    if periods == 1:
        return [q.argmin(axis=-1) for q in Q1]
    acts = []
    for k in range(K):
        Q2 = Q1[k] + expected_next_value(Q1[(k + 1) % K].min(axis=-1), season.models[k][1])
        acts.append(Q2.argmin(axis=-1))
    return acts


def best_of(season, candidates):
    """Evaluate every (parameters, actions) candidate exactly and keep the cheapest."""
    best_cost, best_params = np.inf, None
    for params, acts in candidates:
        c = season.average_cost(acts)
        if c < best_cost:
            best_cost, best_params = c, params
    return best_cost, best_params


def phase_tuned(season, start_levels):
    """Best base-stock rule with a free level per phase: change one phase at a time while it helps."""
    levels = list(start_levels)
    current = season.average_cost(base_stock_actions(season, levels))
    improved = True
    while improved:
        improved = False
        for k in range(season.K):
            for step in (-2, -1, 1, 2):
                trial = list(levels)
                trial[k] += step
                c = season.average_cost(base_stock_actions(season, trial))
                if c < current - 1e-9:
                    current, levels, improved = c, trial, True
    return current, tuple(levels)


def simulate(season, actions, demands, start_phase=0):
    """Run a policy on a given demand path (same path for every policy = a fair comparison).
    Returns per-period records: phase, available units s0, order, demand, lost sales, cost."""
    l = season.l
    pipeline = [0] * l                       # [s0, s1, ..., s_{l-1}]
    rec = {k: [] for k in ("phase", "available", "order", "demand", "lost", "cost")}
    for t, d in enumerate(demands):
        phase = (start_phase + t) % season.K
        s0 = min(pipeline[0], S_MAX)
        idx = (s0,) + tuple(min(x, Q_MAX) for x in pipeline[1:])
        q = int(actions[phase][idx])
        lost = max(d - s0, 0)
        left = max(s0 - d, 0)
        cost = H * left + season.p * lost
        for key, val in (("phase", phase), ("available", s0), ("order", q), ("demand", d), ("lost", lost), ("cost", cost)):
            rec[key].append(val)
        # pipeline moves on: leftover + next arrival, shift, new order at the end
        pipeline = ([left + pipeline[1]] + pipeline[2:] + [q]) if l > 1 else [left + q]
    return {k: np.array(v) for k, v in rec.items()}


def demand_path(season, periods, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.poisson(season.lams[t % season.K]) for t in range(periods)])


class SeasonalInventoryEnv:
    """Simulation environment for reinforcement learning (Gymnasium-style reset/step).
    Observation: (phase, s0, s1, ..., s_{l-1});  action: order 0..Q_MAX;  reward: minus the period's cost.
    Wrap it with gymnasium.Env (Discrete(Q_MAX+1) actions) to train PPO or A2C in Stable-Baselines3."""

    def __init__(self, lams, p, l, episode_length=400, seed=None):
        self.lams, self.p, self.l, self.K = list(lams), p, l, len(lams)
        self.episode_length = episode_length
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t, self.phase = 0, 0
        self.pipeline = [0] * self.l
        return self._obs(), {}

    def _obs(self):
        return np.array([self.phase] + self.pipeline, dtype=np.int64)

    def step(self, action):
        q = int(np.clip(action, 0, Q_MAX))
        d = self.rng.poisson(self.lams[self.phase])
        s0 = self.pipeline[0]
        lost, left = max(d - s0, 0), max(s0 - d, 0)
        cost = H * left + self.p * lost
        self.pipeline = ([left + self.pipeline[1]] + self.pipeline[2:] + [q]) if self.l > 1 else [left + q]
        self.phase = (self.phase + 1) % self.K
        self.t += 1
        truncated = self.t >= self.episode_length
        return self._obs(), -cost, False, truncated, {"demand": d, "lost": lost, "cost": cost}
