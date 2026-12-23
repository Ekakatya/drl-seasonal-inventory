"""Train PPO or A2C (Stable-Baselines3) on the seasonal lost-sales model and score it exactly.

Example:
    python scripts/train.py --algo ppo --lams 7,7,7,7,3,3,3,3 --p 4 --l 2 --seed 0 --steps 1000000

Writes results/rl/<run_name>.json with the learning curve (exact gap at every
evaluation), the final exact gap, a simulated cost of the stochastic policy,
the run time and every setting used. The trained model is saved to
results/rl/models/<run_name>.zip.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from stable_baselines3 import A2C, PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402

from rl_env import SeasonalLostSalesEnv  # noqa: E402
from rl_eval import exact_cost, simulated_cost  # noqa: E402
from seasonal_inventory import Season  # noqa: E402

OPT_CACHE = os.path.join(ROOT, "results", "rl", "optimal_costs.json")


def optimal_cost(lams, p, l):
    """Exact optimum, cached because l = 3 takes a little while."""
    key = f"{','.join(map(str, lams))}|p={p}|l={l}"
    cache = json.load(open(OPT_CACHE)) if os.path.exists(OPT_CACHE) else {}
    if key not in cache:
        cache[key] = Season(lams, p, l).average_cost()
        os.makedirs(os.path.dirname(OPT_CACHE), exist_ok=True)
        json.dump(cache, open(OPT_CACHE, "w"), indent=1)
    return cache[key]


class ExactEvalCallback(BaseCallback):
    """Every eval_freq environment steps: read the greedy policy and evaluate it exactly."""

    def __init__(self, season, opt, use_phase, eval_freq):
        super().__init__()
        self.season, self.opt, self.use_phase, self.eval_freq = season, opt, use_phase, eval_freq
        self.curve, self.next_eval = [], eval_freq
        self.best = (np.inf, None)

    def _evaluate(self):
        cost, acts = exact_cost(self.model, self.season, self.use_phase)
        gap = 100 * (cost - self.opt) / self.opt
        self.curve.append({"steps": int(self.num_timesteps), "cost": float(cost), "gap_pct": float(gap)})
        print(f"  {self.num_timesteps:>9,d} steps  cost {cost:.4f}  gap {gap:6.2f}%", flush=True)
        if cost < self.best[0]:
            self.best = (cost, int(self.num_timesteps))

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.eval_freq
        return True


def build(args, env):
    net = dict(pi=args.net, vf=args.net)
    policy_kwargs = dict(net_arch=net, activation_fn=torch.nn.ReLU)
    if args.algo == "ppo":
        return PPO("MlpPolicy", env, learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch_size,
                   n_epochs=args.n_epochs, gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=0.2,
                   ent_coef=args.ent, vf_coef=0.5, max_grad_norm=0.5, policy_kwargs=policy_kwargs,
                   seed=args.seed, device="cpu", verbose=0)
    return A2C("MlpPolicy", env, learning_rate=args.lr, n_steps=args.n_steps, gamma=args.gamma,
               gae_lambda=1.0, ent_coef=args.ent, vf_coef=0.25, max_grad_norm=0.5,
               policy_kwargs=policy_kwargs, seed=args.seed, device="cpu", verbose=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "a2c"], default="ppo")
    ap.add_argument("--lams", default="7,7,7,7,3,3,3,3", help="mean demand per phase")
    ap.add_argument("--p", type=float, default=4)
    ap.add_argument("--l", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--no-phase", action="store_true", help="hide the season phase from the agent")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-epochs", type=int, default=10)
    ap.add_argument("--net", default="150,120,80,20", help="hidden layers, as in Gijsbrechts et al. (2022)")
    ap.add_argument("--eval-freq", type=int, default=100_000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "rl"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    args.lams = [float(x) for x in args.lams.split(",")]
    args.net = [int(x) for x in args.net.split(",")]
    if args.n_steps is None:
        args.n_steps = 256 if args.algo == "ppo" else 20
    use_phase = not args.no_phase
    swing = f"{args.lams[0]:g}-{args.lams[-1]:g}"
    name = args.name or f"{args.algo}_s{swing}_p{args.p:g}_l{args.l}_{'phase' if use_phase else 'nophase'}_seed{args.seed}"
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)

    season = Season(args.lams, args.p, args.l)
    opt = optimal_cost(args.lams, args.p, args.l)
    env_kwargs = dict(lams=args.lams, p=args.p, l=args.l, use_phase=use_phase)
    env = make_vec_env(SeasonalLostSalesEnv, n_envs=args.n_envs, seed=args.seed, env_kwargs=env_kwargs)
    model = build(args, env)

    print(f"{name}: optimum {opt:.4f}", flush=True)
    cb = ExactEvalCallback(season, opt, use_phase, args.eval_freq)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    train_time = time.time() - t0
    # The callback fires during rollout collection, i.e. before that rollout's gradient update.
    # Evaluate the final network once more so the reported final gap belongs to the saved model.
    if cb.curve and cb.curve[-1]["steps"] == model.num_timesteps:
        cb.curve.pop()
    cb._evaluate()

    final = cb.curve[-1]
    sim = simulated_cost(model, lambda s: SeasonalLostSalesEnv(seed=s, **env_kwargs), periods=50_000, seed=123)
    model.save(os.path.join(args.out, "models", name + ".zip"))  # explicit suffix: names like lr0.001 contain dots
    result = {
        "name": name, "algo": args.algo, "lams": args.lams, "p": args.p, "l": args.l, "seed": args.seed,
        "use_phase": use_phase, "steps": int(model.num_timesteps), "optimal_cost": opt,
        "final_cost": final["cost"], "final_gap_pct": final["gap_pct"],
        "best_cost": cb.best[0], "best_gap_pct": 100 * (cb.best[0] - opt) / opt, "best_at_steps": cb.best[1],
        "stochastic_sim_cost": sim, "stochastic_sim_gap_pct": 100 * (sim - opt) / opt,
        "train_minutes": train_time / 60, "curve": cb.curve,
        "hyperparameters": {k: v for k, v in vars(args).items() if k not in ("out",)},
    }
    json.dump(result, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
    print(f"done: final gap {final['gap_pct']:.2f}%, stochastic policy {result['stochastic_sim_gap_pct']:.2f}%, "
          f"{train_time/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
