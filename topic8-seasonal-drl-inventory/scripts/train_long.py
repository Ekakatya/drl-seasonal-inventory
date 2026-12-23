"""PPO vs the capped lead-time-aware rule for long lead times (no exact optimum): both are simulated
on the same demand. Put in scripts/ and run from the repository root:
    python scripts/train_long.py --l 6 8 --seed 0 1 2            (trains new models)
    python scripts/train_long.py --l 1 2 3 4 --seed 0 1 2 --existing  (only evaluates trained models)
"""
import argparse, json, os, sys
sys.path.insert(0, 'src')
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from rl_env import SeasonalLostSalesEnv, encode
from seasonal_inventory import S_MAX, Q_MAX

def simulate(policy, lams, p, l, seed, chains=200, periods=2000, burn=200):
    """Average cost per period over many parallel chains. The same seed gives the same demand."""
    rng = np.random.default_rng(seed)
    pipe, total, K = np.zeros((chains, l), dtype=int), 0.0, len(lams)
    for t in range(periods + burn):
        k = t % K
        q = policy(k, pipe)
        d = rng.poisson(lams[k], chains)
        left, lost = np.maximum(pipe[:, 0] - d, 0), np.maximum(d - pipe[:, 0], 0)
        if t >= burn:
            total += (left + p * lost).mean()
        new = np.concatenate([pipe[:, 1:], q[:, None]], axis=1)
        new[:, 0] = np.minimum(new[:, 0] + left, S_MAX)
        pipe = new
    return total / periods

def rule(z, cap, lams, l):
    K = len(lams)
    mu = np.array([sum(lams[(k + j) % K] for j in range(l + 1)) for k in range(K)])
    S = np.rint(mu + z * np.sqrt(mu))
    return lambda k, pipe: np.clip(S[k] - pipe.sum(1), 0, cap).astype(int)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--l', type=int, nargs='+', required=True)
    ap.add_argument('--p', type=float, default=4)
    ap.add_argument('--lams', default='7,7,7,7,3,3,3,3')
    ap.add_argument('--seed', type=int, nargs='+', default=[0])
    ap.add_argument('--steps', type=int, default=2_000_000)
    ap.add_argument('--existing', action='store_true', help='use the models in results/rl/models')
    args = ap.parse_args()
    for l in args.l:
        for seed in args.seed:
            path = None
            if args.existing:
                sw = [float(x) for x in args.lams.split(',')]
                path = f'results/rl/models/ppo_s{sw[0]:g}-{sw[-1]:g}_p{args.p:g}_l{l}_phase_seed{seed}.zip'
            run(argparse.Namespace(**{**vars(args), 'l': l, 'seed': seed, 'model': path}))

def run(a):
    lams = [float(x) for x in a.lams.split(',')]
    if a.model:
        model = PPO.load(a.model, device='cpu')
    else:
        env = make_vec_env(SeasonalLostSalesEnv, n_envs=8, seed=a.seed,
                           env_kwargs=dict(lams=lams, p=a.p, l=a.l))
        net = [150, 120, 80, 20]
        model = PPO('MlpPolicy', env, learning_rate=3e-4, n_steps=256, batch_size=256, n_epochs=10, gamma=0.99,
                    gae_lambda=0.95, policy_kwargs=dict(net_arch=dict(pi=net, vf=net)), seed=a.seed, device='cpu')
        model.learn(total_timesteps=a.steps, progress_bar=False)

    def ppo(k, pipe):
        obs = encode(np.full(len(pipe), k), pipe, len(lams))
        return model.predict(obs, deterministic=True)[0]

    # tune the rule on one demand sample, then compare both on a fresh one
    grid = [(z, c) for z in (-.75, -.5, -.25, 0, .25, .5, .75) for c in (6, 7, 8, 9, 10, 12, Q_MAX)]
    z, c = min(grid, key=lambda g: simulate(rule(*g, lams, a.l), lams, a.p, a.l, 1, periods=400))
    res = dict(l=a.l, p=a.p, lams=lams, seed=a.seed, z=z, cap=c,
               rule_cost=simulate(rule(z, c, lams, a.l), lams, a.p, a.l, 99),
               ppo_cost=simulate(ppo, lams, a.p, a.l, 99))
    res['ppo_vs_rule_pct'] = 100 * (res['ppo_cost'] / res['rule_cost'] - 1)
    print(res)
    os.makedirs('results/long', exist_ok=True)
    name = f"results/long/ppo_s{lams[0]:g}-{lams[-1]:g}_p{a.p:g}_l{a.l}_seed{a.seed}"
    if not a.model:
        model.save(name + '.zip')
    json.dump(res, open(name + '.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
