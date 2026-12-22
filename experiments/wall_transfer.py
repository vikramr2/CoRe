"""Iteration 019 (Proposal): side transfer of the dynamic regime on CartPole with a reflecting centre wall.

Network (task CartPoleX1A, models/helpers/tasks.py): one controller over (x, theta, theta_dot) (the 6 x 6 x 4 'xgrid'
encoder, 144 neurons, x-major: the first 72 at x < 0), two latents of 16, and ONE action community of 32 neurons whose
first 16 read out 'left' and last 16 'right' (Agent's readout partition: the policy and the Eq. 4b task credit act on
the halves, the walk and the map term on the four communities C, L1, L2, A). Model v4 on the flow engine in the dynamic
regime (map term on, --lam 0.05) by default; --lam 0 gives partial and --p-cross 0 full.

One agent trains through the phases in order, each continuing from the previous phase's final W (and critic, beta and
annealed task rate): by default R:200:50,L:200:50,std:400:100 = 200 episodes of the right-only wall task (cart on the
left half; tasks.CartPoleWall), 200 of the left-only one, 400 of standard CartPole-v1, with a W snapshot (and the
held-out evaluate() / diagnostics()) every 50, 50 and 100 episodes. Run from the repo root:
  python -m experiments.wall_transfer train --seed S [--out DIR] [--phases ...] [--lam L] [--p-cross P]
    -> DIR/s<S>.npz: W_ep<k> (k = global episode, 0 = init), beta_ep<k>, mask, m, roles, mr, rroles, config, phases, u
       DIR/s<S>.json: returns per episode, phase per episode, snapshot evals; DIR/s<S>.ckpt.npz while running (resumed)
  python -m experiments.wall_transfer eval --model DIR/s<S>.npz [--plan "200:L,std;400:std"] [--episodes 50]
    -> DIR/eval_s<S>.json: per (network episode, condition) the frozen returns and activations (eval_condition)
Plan: ';'-separated networks, each <snapshot episode>:<conditions>, conditions from R, L, mix (wall, random side per
episode), std (CartPole-v1). The default is the network after R (episode 200) on L-only and standard, and the network
after L (episode 400) on standard. experiments/wall_analysis.py summarises both outputs.
DIR defaults to experiments/results/wall_transfer/<regime> (regime from lam and p_cross)."""
import argparse
import copy
import dataclasses
import json
import pathlib
import time

import gymnasium as gym
import numpy as np

from mapstdp import core
from models.basic import OUT, Agent, Config, load_checkpoint, save_checkpoint
from models.helpers.tasks import WALL_ENVS

TASK = "CartPoleX1A"
PHASES = "R:200:50,L:200:50,std:400:100"
PLAN = "200:L,std;400:std"
V4 = dict(backend="flow", rule="emergent", td_norm=0.04, p_cc=0.0, beta_kappa=0.01, beta_max=16.0, eta=5.0)
WALL_EVAL_SEED = 4417  # frozen evaluation stream (seed, WALL_EVAL_SEED, network episode, condition index)
D_EVERY = 5  # eval: map equation of the visited frames' walk on every D_EVERY-th frame


def parse_phases(spec):
    """'R:200:50,...' -> [(env key, episodes, snapshot every), ...]."""
    out = []
    for tok in spec.split(","):
        k, n, e = tok.split(":")
        assert k in WALL_ENVS and int(n) % int(e) == 0, tok
        out.append((k, int(n), int(e)))
    return out


def regime(lam, p_cross):
    return "full" if p_cross == 0 else ("dynamic" if lam > 0 else "partial")


def make_cfg(seed, lam=0.05, p_cross=0.05):
    return Config(task=TASK, seed=seed, lam=lam, p_cross=p_cross, **V4)


def train(cfg, phases, out):
    """Train one agent through the phases (module doc), checkpointing at every snapshot; returns the result dict."""
    out.mkdir(parents=True, exist_ok=True)
    fn, ck = out / f"s{cfg.seed}.json", out / f"s{cfg.seed}.ckpt.npz"
    agent = Agent(cfg)
    if ck.exists():
        returns, evals, snaps, resumes, wall = load_checkpoint(ck, agent)
        resumes += 1
        print(f"resumed from {ck.name} at episode {len(returns)}", flush=True)
    else:
        returns, evals, resumes, wall = [], [], 0, 0.0
        evals.append({"episode": 0, "phase": "init", "beta": agent.beta, **agent.evaluate(), **agent.diagnostics()})
        snaps = {"W_ep0": agent.W.copy(), "beta_ep0": np.array(agent.beta)}
    sched = [(k, e, start) for (k, n, e), start in zip(phases, np.cumsum([0] + [n for _, n, _ in phases]))
             for _ in range(n)]
    envs = {k: gym.make(WALL_ENVS[k]) for k, _, _ in phases}
    t0 = time.perf_counter() - wall
    for g in range(len(returns), len(sched)):
        k, every, start = sched[g]
        returns.append(agent.episode(envs[k]))
        if (g + 1 - start) % every == 0:
            snaps[f"W_ep{g + 1}"], snaps[f"beta_ep{g + 1}"] = agent.W.copy(), np.array(agent.beta)
            evals.append({"episode": g + 1, "phase": k, "beta": agent.beta, **agent.evaluate(), **agent.diagnostics()})
            ev = evals[-1]
            print(f"ep {g + 1} [{k}] last{every} {np.mean(returns[-every:]):.1f} D {ev['D']:.3f} "
                  f"persist_LA {ev['persist_LA']:.3f} P(right) {ev['P1d_mean_right']:.3f} beta {agent.beta:.2f} "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            if g + 1 < len(sched):
                save_checkpoint(ck, agent, returns, evals, snaps, resumes, time.perf_counter() - t0)
    res = dict(task=TASK, seed=cfg.seed, lam=cfg.lam, p_cross=cfg.p_cross, regime=regime(cfg.lam, cfg.p_cross),
               phases=[list(p) for p in phases], phase=[k for k, _, _ in sched], returns=returns, evals=evals,
               frames=agent.frames, resumes=resumes, minutes=(time.perf_counter() - t0) / 60)
    fn.write_text(json.dumps(res))
    np.savez_compressed(out / f"s{cfg.seed}.npz", **{k: np.asarray(x) for k, x in snaps.items()}, mask=agent.mask,
                        m=agent.m, roles=agent.roles, mr=agent.mr, rroles=agent.rroles, u=agent.u,
                        config=json.dumps(dataclasses.asdict(cfg)), phases=json.dumps(res["phases"]))
    try:
        ck.unlink(missing_ok=True)
    except OSError:  # a filesystem that forbids deletes: the finished result supersedes the checkpoint
        pass
    return res


def load_agent(path, episode):
    """A frozen-evaluation agent: the saved run's Config with W and beta of snapshot `episode`."""
    z = np.load(path, allow_pickle=False)
    cfg = Config(**json.loads(str(z["config"])))
    a = Agent(cfg)
    assert (z["mask"] == a.mask).all() and (z["mr"] == a.mr).all(), "saved layout differs from the rebuilt one"
    a.W, a.beta = z[f"W_ep{episode}"].astype(float), float(z[f"beta_ep{episode}"])
    return a


def eval_condition(agent, cond, episodes, rng):
    """Frozen rollouts (no plasticity: W, critic, beta fixed) of `episodes` episodes in condition cond. Per episode:
    return, length, wall side, bounces, fraction of right actions, mean P(right) (Eq. 1d / 1e on the readout halves),
    mean readout shares of the walk (C, L1, L2, A_left, A_right) and of the controller's x < 0 / x > 0 halves, and the
    mean map equation D of the visited frames' walk (every D_EVERY-th frame); plus agent.evaluate() on the held-out
    stimuli."""
    a = copy.deepcopy(agent)
    a.rng = rng
    env, rows = gym.make(WALL_ENVS[cond]), []
    nc = int(a.ctrl.sum())
    cneg = np.zeros(len(a.m), bool)
    cneg[np.flatnonzero(a.ctrl)[:nc // 2]] = True
    for _ in range(episodes):
        o, info = env.reset(seed=int(a.rng.integers(1 << 30)))
        R, done, n, bounce, acts, Pr, shares, Ds = 0.0, False, 0, 0, [], [], [], []
        while not done:
            v = a.stim(o)
            pi, _, act = a.frame(v)
            pr = np.bincount(a.mr, pi, a.Kr)
            Pr.append(core.policy(pr, a.rroles, a.beta)[-1])
            shares.append(np.r_[pr, pi[cneg].sum(), pi[a.ctrl & ~cneg].sum()])
            if n % D_EVERY == 0:
                p, q, _, _ = core.module_stats(a.W, pi, a.m, a.K)
                Ds.append(core.map_equation(p, q, pi))
            o, r, term, trunc, info = env.step(act)
            R, done, n, bounce = R + r, term or trunc, n + 1, bounce + bool(info.get("bounce"))
            acts.append(act)
        rows.append(dict(ret=R, length=n, side=info.get("side", "std"), bounces=bounce,
                         frac_right=float(np.mean(acts)), P_right=float(np.mean(Pr)),
                         shares=np.mean(shares, 0).tolist(), D=float(np.mean(Ds))))
    rets = [r["ret"] for r in rows]
    return dict(condition=cond, episodes=rows, mean=float(np.mean(rets)), sd=float(np.std(rets)),
                share_labels=[*map(str, a.rroles), "C_xneg", "C_xpos"], held_out=agent.evaluate())


def evaluate_plan(path, plan, episodes):
    z = np.load(path, allow_pickle=False)
    seed = json.loads(str(z["config"]))["seed"]
    out = []
    for net in plan.split(";"):
        ep, conds = net.split(":")
        agent = load_agent(path, int(ep))
        for i, cond in enumerate(conds.split(",")):
            assert cond in WALL_ENVS, cond
            r = eval_condition(agent, cond, episodes, np.random.default_rng((seed, WALL_EVAL_SEED, int(ep), i)))
            out.append(dict(network_episode=int(ep), **r))
            print(f"network ep {ep} on {cond}: return {r['mean']:.1f} +- {r['sd']:.1f} over {episodes}", flush=True)
    return dict(model=str(path), seed=seed, episodes=episodes, plan=plan, results=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--phases", default=PHASES)
    t.add_argument("--lam", type=float, default=0.05, help="map term rate (0.05 dynamic, 0 partial)")
    t.add_argument("--p-cross", type=float, default=0.05, help="cross-module connection probability (0 = full)")
    t.add_argument("--out", default=None)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--plan", default=PLAN)
    e.add_argument("--episodes", type=int, default=50)
    a = ap.parse_args()
    if a.cmd == "train":
        out = pathlib.Path(a.out) if a.out else OUT / "wall_transfer" / regime(a.lam, a.p_cross)
        train(make_cfg(a.seed, a.lam, a.p_cross), parse_phases(a.phases), out)
    else:
        path = pathlib.Path(a.model)
        res = evaluate_plan(path, a.plan, a.episodes)
        (path.parent / f"eval_{path.stem}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
