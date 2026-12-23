"""Gymnasium environment for the seasonal lost-sales model.

The dynamics are exactly those of seasonal_inventory.Season, so a policy
learned here can be scored exactly with Season.average_cost:

    period t:  s0 units available (stock + order arriving now), phase k
               order q in {0, ..., 20}, arrives l periods later
               demand d ~ Poisson(lambda_k)
               cost  = h * (s0 - d)^+ + p * (d - s0)^+
               next  = (min((s0 - d)^+ + s1, S_MAX), s2, ..., s_{l-1}, q), phase k+1 mod K

Observation (what the network sees):
    one-hot phase (K numbers, omitted when use_phase=False)
    s0 / S_MAX and s_i / Q_MAX for the open orders (all in [0, 1])
"""

import gymnasium as gym
import numpy as np

from seasonal_inventory import H, Q_MAX, S_MAX


def encode(phase, pipeline, K, use_phase=True):
    """Vectorised observation encoding.
    phase: int array (n,), pipeline: int array (n, l). Returns float32 array (n, obs_dim)."""
    pipeline = np.asarray(pipeline, dtype=np.float32)
    scaled = pipeline.copy()
    scaled[:, 0] /= S_MAX
    if scaled.shape[1] > 1:
        scaled[:, 1:] /= Q_MAX
    if not use_phase:
        return scaled
    onehot = np.zeros((len(phase), K), dtype=np.float32)
    onehot[np.arange(len(phase)), np.asarray(phase)] = 1.0
    return np.concatenate([onehot, scaled], axis=1)


class SeasonalLostSalesEnv(gym.Env):
    """Lost-sales inventory with a visible demand season.

    Episodes are truncated after `episode_length` periods (the task itself never ends);
    Stable-Baselines3 bootstraps the value at truncation, so this does not bias learning.
    Each episode starts in a random phase with a random pipeline, so the agent sees
    the whole cycle from many starting points.
    """

    metadata = {"render_modes": []}

    def __init__(self, lams, p, l, use_phase=True, episode_length=200, reward_scale=10.0, seed=None):
        super().__init__()
        self.lams, self.p, self.l, self.K = list(lams), float(p), int(l), len(lams)
        self.use_phase = use_phase
        self.episode_length = episode_length
        self.reward_scale = reward_scale
        obs_dim = (self.K if use_phase else 0) + self.l
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(Q_MAX + 1)
        self._rng = np.random.default_rng(seed)

    def _obs(self):
        return encode(np.array([self.phase]), np.array([self.pipeline]), self.K, self.use_phase)[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.t = 0
        self.phase = int(self._rng.integers(self.K))
        # random start: some stock and some open orders, so all regions of the state space get visited
        self.pipeline = [int(self._rng.integers(0, 26))] + [int(self._rng.integers(0, 11)) for _ in range(self.l - 1)]
        return self._obs(), {}

    def step(self, action):
        q = int(action)
        d = int(self._rng.poisson(self.lams[self.phase]))
        s0 = self.pipeline[0]
        lost, left = max(d - s0, 0), max(s0 - d, 0)
        cost = H * left + self.p * lost
        if self.l > 1:
            self.pipeline = [min(left + self.pipeline[1], S_MAX)] + self.pipeline[2:] + [q]
        else:
            self.pipeline = [min(left + q, S_MAX)]
        self.phase = (self.phase + 1) % self.K
        self.t += 1
        truncated = self.t >= self.episode_length
        info = {"cost": cost, "lost": lost, "demand": d}
        return self._obs(), -cost / self.reward_scale, False, truncated, info
