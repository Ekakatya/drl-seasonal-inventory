"""Exact evaluation of a trained policy network.

We read the network's most likely order (greedy action) in every state of the
model, which turns the network into a fixed lookup-table policy. Its long-run
average cost is then computed exactly with relative value iteration
(Season.average_cost), the same method used for the optimum and the heuristics.
"""

import numpy as np
import torch

from rl_env import encode
from seasonal_inventory import Q_MAX, state_shape


def all_states(l):
    """Every pipeline state (s0, s1, ..., s_{l-1}) of the DP grid, in C order."""
    shape = state_shape(l)
    grids = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1), shape


@torch.no_grad()
def greedy_actions(model, season, use_phase=True, batch=65536):
    """Most likely order in every (phase, state); returns a list of K int arrays shaped like the state grid."""
    states, shape = all_states(season.l)
    policy = model.policy
    policy.set_training_mode(False)
    acts = []
    for k in range(season.K):
        out = np.empty(len(states), dtype=np.int64)
        for i in range(0, len(states), batch):
            chunk = states[i:i + batch]
            obs = encode(np.full(len(chunk), k), chunk, season.K, use_phase)
            obs_t = torch.as_tensor(obs, device=policy.device)
            dist = policy.get_distribution(obs_t)
            out[i:i + batch] = dist.distribution.probs.argmax(dim=1).cpu().numpy()
        acts.append(out.reshape(shape).clip(0, Q_MAX))
    return acts


def exact_cost(model, season, use_phase=True):
    """Exact long-run average cost per period of the greedy policy."""
    acts = greedy_actions(model, season, use_phase)
    return season.average_cost(acts), acts


def simulated_cost(model, env_fn, periods=100_000, deterministic=False, seed=0):
    """Average cost per period when the network acts in simulation (stochastic by default)."""
    env = env_fn(seed)
    env.episode_length = periods + 1
    obs, _ = env.reset(seed=seed)
    total = 0.0
    for _ in range(periods):
        a, _ = model.predict(obs, deterministic=deterministic)
        obs, _, _, _, info = env.step(int(a))
        total += info["cost"]
    return total / periods
