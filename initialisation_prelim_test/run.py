"""Initialisation prelim test: train one Map-STDP network through R -> L -> mixed on the pushed stick, then the frozen
tests (README.md, task_schematic.png). Run from the repo root:
  python -m initialisation_prelim_test.run train --seed S [--phases R:200:50,L:200:50,mix:400:100] [--lam 0.05]
      [--p-cross 0.05] [--max-steps 2000] [--out DIR]
    -> DIR/s<S>.npz (W_ep<k>, beta_ep<k>, mask, m, roles, config, phases), DIR/s<S>.json (returns, evals, monitors);
       DIR/s<S>.ckpt.npz while running (resumed after an interruption)
  python -m initialisation_prelim_test.run eval --model DIR/s<S>.npz [--plan "200:L,mix;400:mix"] [--episodes 50]
    -> DIR/eval_s<S>.json
DIR defaults to initialisation_prelim_test/results/<regime>: dynamic, partial (--lam 0) or full (--p-cross 0), plus
_px<p> for another --p-cross and _<phases> for another schedule
(e.g. results/dynamic_px0.25, results/dynamic_mix-400-100).

Network (model v4, flow engine): controller C = 12 x 12 Gaussian RFs over (theta, omega) (144 neurons, theta-major:
the first 72 tuned to theta < 0), latents L1, L2 (16 each), and ONE action community A of 56 neurons = 7 blocks of 8:
[none | L weak, med, strong | R weak, med, strong]. The walk, the map term and every structure metric use the
communities C, L1, L2, A. --a-split 3 makes A three communities (none 8, L 24, R 24 neurons) and --a-split 7 seven
(one per block), wired like the other communities (0.5 within, --p-cross between; C -> each part is a routing pair),
so the map term also separates them. The readout (policy, Eq. 4b task credit) is the same in every split and depends
on the phase:
  R:          none | push weak (L-weak + R-weak blocks) | push med | push strong      -> env actions 0-3 (push right)
  L, mix:     none | L weak | L med | L strong | R weak | R med | R strong             -> env actions 0-6
The agent continues from the previous phase's final W, critic, beta and annealed task rate."""
import argparse
import copy
import dataclasses
import json
import math
import pathlib
import time

import gymnasium as gym
import numpy as np

from mapstdp import core
from models.basic import Agent, Config, load_checkpoint, save_checkpoint
from models.helpers import tasks
from models.helpers.tasks import LATENTS, Task

from .stick_env import BAND, ENVS, FLAT, OMEGA_MAX

HERE = pathlib.Path(__file__).resolve().parent
A_SPLITS = {1: (56,), 3: (8, 24, 24), 7: (8,) * 7}  # --a-split: A as 1 community, none / L / R, or the 7 blocks
LATENT_OPTS = (2, 0)  # --latents: the two latent modules L1, L2 (16 each), or none
TASKS_BY_SPLIT = {k: f"StickWall{k}A" for k in A_SPLITS}  # with latents (the names of the first runs)
TASK_NAME = {(k, n): TASKS_BY_SPLIT[k] if n == 2 else f"StickWall{k}A_noL" for k in A_SPLITS for n in LATENT_OPTS}
TASK = TASKS_BY_SPLIT[1]
ROUTES = {"std": None, "noCA": {"L": 0.6, "A": 0.0}}  # --route: controller -> L / A connection probabilities
ROUTE_TASK = {k: f"StickWall{k}A_noCA" for k in A_SPLITS}  # noCA: no C -> A synapses, C -> L at 0.6 (latents on)
N_GRID, A_BLOCK, N_BLOCKS = 12, 8, 7
BLOCKS = ("none", "L weak", "L med", "L strong", "R weak", "R med", "R strong")
R_READOUT = np.array([0, 1, 2, 3, 1, 2, 3])  # block -> R-phase readout group (push level = L block + R block)
PHASES = "R:200:50,L:200:50,mix:400:100"
PLAN = "200:L,mix;400:mix"
V4 = dict(backend="flow", rule="emergent", td_norm=0.04, p_cc=0.0, beta_kappa=0.01, beta_max=16.0, eta=5.0)
EVAL_SEED = 5179
REWARD_SCALE = 0.1  # r_f of Eq. 4c = 0.1 x the env reward (in-band +1, push cost); td_norm rescales delta anyway


def stick_stimulus(o, m, roles, n=N_GRID):
    """v(o): conjunctive Gaussian RFs on an n x n grid over (theta / 90 deg, omega / OMEGA_MAX) clipped to [-1, 1],
    sigma = the grid spacing; theta-major, so the first n^2 / 2 controller neurons are tuned to theta < 0. Sums to 1."""
    z = np.clip(np.array([o[0] / FLAT, o[1] / OMEGA_MAX], float), -1, 1)
    g = np.linspace(-1, 1, n)
    c = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    d = (((c - z) / (2 / (n - 1))) ** 2).sum(1) / 2
    b = np.exp(-(d - d.min()))
    v = np.zeros(len(m))
    v[roles[m] == "C"] = b / b.sum()
    return v


@dataclasses.dataclass
class StickTask(Task):
    a_parts: tuple = (A_BLOCK * N_BLOCKS,)  # sizes of A's communities, in neuron order (none, L blocks, R blocks)
    latents: tuple = LATENTS  # sizes of the latent modules; () removes them
    p_route: dict | None = None  # controller -> L / A probabilities (core.build_network); None: 0.3 to both

    @property
    def sizes(self):
        return (self.n_ctrl, *self.latents, *self.a_parts)

    @property
    def roles(self):
        return "C" + "L" * len(self.latents) + "A" * len(self.a_parts)

    def stim(self, o, m, roles):
        return stick_stimulus(o, m, roles)


for (_k, _n), _name in TASK_NAME.items():  # the readout is the same 7 blocks of 8 neurons in every variant
    tasks.ALL_TASKS[_name] = StickTask(ENVS["mix"], N_BLOCKS, N_GRID ** 2, 800, lambda r, term: REWARD_SCALE * r,
                                       "stick", a_split=True, a_parts=A_SPLITS[_k], latents=LATENTS if _n else ())


for _k, _name in ROUTE_TASK.items():
    tasks.ALL_TASKS[_name] = StickTask(ENVS["mix"], N_BLOCKS, N_GRID ** 2, 800, lambda r, term: REWARD_SCALE * r,
                                       "stick", a_split=True, a_parts=A_SPLITS[_k], p_route=ROUTES["noCA"])


def task_name(a_split, latents, route="std"):
    """Registered task of the A split, latents and --route (noCA needs the latents: they are A's only input)."""
    assert route == "std" or latents == 2, "--route noCA: A is reached only through the latents"
    return ROUTE_TASK[a_split] if route == "noCA" else TASK_NAME[a_split, latents]


def set_readout(agent, phase):
    """Point the agent's readout partition at the phase's action groups (module doc); the community partition is
    untouched. Returns the number of readout groups (= the environment's actions)."""
    amods = np.flatnonzero(agent.roles == "A")  # A's communities (one, or the --a-split parts), last in module order
    a0 = int(amods[0])
    idx = np.flatnonzero(np.isin(agent.m, amods))
    block = np.arange(len(idx)) * N_BLOCKS // len(idx)
    grp, n = (R_READOUT[block], 4) if phase == "R" else (block, N_BLOCKS)
    agent.mr = agent.m.copy()
    agent.mr[idx] = a0 + grp
    agent.rroles, agent.Kr = np.r_[agent.roles[:a0], ["A"] * n], a0 + n
    agent.A = np.flatnonzero(agent.rroles == "A")
    agent.groups = [np.flatnonzero(agent.mr == a) for a in agent.A]
    return n


def parse_phases(spec):
    out = []
    for tok in spec.split(","):
        k, n, e = tok.split(":")
        assert k in ENVS and int(n) % int(e) == 0, tok
        out.append((k, int(n), int(e)))
    return out


def regime(lam, p_cross, phases=PHASES, a_split=1, latents=2, engine="flow", relu_theta=1.0, shaping="none",
           shaping_c=1.0, start=(50.0, 80.0), route="std", exempt_la=False):
    """Result folder name: full / dynamic / partial, with _px<p_cross> when p_cross is not the default 0.05 and
    _<phases> when the schedule is not the default (e.g. a from-scratch control run of one phase)."""
    r = "full" if p_cross == 0 else ("dynamic" if lam > 0 else "partial")
    r += f"_px{p_cross:g}" if p_cross not in (0, 0.05) else ""
    r += f"_a{a_split}" if a_split != 1 else ""
    r += "_noL" if latents == 0 else ""
    r += "_noCA" if route == "noCA" else ""
    r += "_exLA" if exempt_la else ""
    r += f"_relu{relu_theta:g}" if engine == "relu" else ""
    r += f"_shape{shaping_c:g}" if shaping != "none" else ""
    r += f"_start{start[0]:g}-{start[1]:g}" if tuple(start) != (50.0, 80.0) else ""
    return r + ("" if phases == PHASES else "_" + phases.replace(":", "-").replace(",", "_"))


def make_env(phase, max_steps, env_kw=None):
    """env_kw: StickWall options (shaping, shaping_c)."""
    return gym.make(ENVS[phase], max_steps=max_steps, disable_env_checker=True, **(env_kw or {}))


def snapshot_eval(agent, phase):
    """evaluate() and diagnostics() on the held-out stimuli under the phase's readout."""
    return {"phase": phase, "beta": agent.beta, **agent.evaluate(), **agent.diagnostics()}


def train(cfg, phases, out, max_steps, env_kw=None):
    out.mkdir(parents=True, exist_ok=True)
    fn, ck = out / f"s{cfg.seed}.json", out / f"s{cfg.seed}.ckpt.npz"
    agent = Agent(cfg)
    sched = [(k, e, start) for (k, n, e), start in zip(phases, np.cumsum([0] + [n for _, n, _ in phases]))
             for _ in range(n)]
    if ck.exists():
        returns, evals, snaps, resumes, wall = load_checkpoint(ck, agent)
        resumes += 1
        print(f"resumed from {ck.name} at episode {len(returns)}", flush=True)
    else:
        set_readout(agent, phases[0][0])
        returns, evals, resumes, wall = [], [{"episode": 0, **snapshot_eval(agent, phases[0][0])}], 0, 0.0
        snaps = {"W_ep0": agent.W.copy(), "beta_ep0": np.array(agent.beta)}
    envs = {k: make_env(k, max_steps, env_kw) for k, _, _ in phases}
    t0, cur = time.perf_counter() - wall, None
    for g in range(len(returns), len(sched)):
        k, every, start = sched[g]
        if k != cur:
            set_readout(agent, k)
            cur = k
        returns.append(agent.episode(envs[k]))
        if (g + 1 - start) % every == 0:
            snaps[f"W_ep{g + 1}"], snaps[f"beta_ep{g + 1}"] = agent.W.copy(), np.array(agent.beta)
            evals.append({"episode": g + 1, **snapshot_eval(agent, k)})
            ev = evals[-1]
            print(f"ep {g + 1} [{k}] last{every} return {np.mean(returns[-every:]):.1f} D {ev['D']:.3f} "
                  f"persist_LA {ev['persist_LA']:.3f} beta {agent.beta:.2f} frames {agent.frames} "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            if g + 1 < len(sched):
                save_checkpoint(ck, agent, returns, evals, snaps, resumes, time.perf_counter() - t0)
    res = dict(task=cfg.task, seed=cfg.seed, lam=cfg.lam, p_cross=cfg.p_cross, regime=out.name,
               phases=[list(p) for p in phases], phase=[k for k, _, _ in sched], returns=returns, evals=evals,
               frames=agent.frames, max_steps=max_steps, env=env_kw or {}, resumes=resumes,
               minutes=(time.perf_counter() - t0) / 60)
    fn.write_text(json.dumps(res))
    np.savez_compressed(out / f"s{cfg.seed}.npz", **{k: np.asarray(x) for k, x in snaps.items()}, mask=agent.mask,
                        m=agent.m, roles=agent.roles, u=agent.u, config=json.dumps(dataclasses.asdict(cfg)),
                        phases=json.dumps(res["phases"]), max_steps=max_steps,
                        env=json.dumps(env_kw or {}))
    ck.unlink(missing_ok=True)
    return res


def load_agent(path, episode):
    z = np.load(path, allow_pickle=False)
    a = Agent(Config(**json.loads(str(z["config"]))))
    assert (z["mask"] == a.mask).all(), "saved layout differs from the rebuilt one"
    a.W, a.beta = z[f"W_ep{episode}"].astype(float), float(z[f"beta_ep{episode}"])
    return a, int(z["max_steps"]), json.loads(str(z["env"])) if "env" in z.files else {}


def eval_condition(agent, cond, episodes, rng, max_steps, env_kw=None):
    """Frozen rollouts (W, critic, beta fixed) in condition cond with that condition's readout. Per episode: return,
    length, fraction of steps in the band, mean |theta| (deg), stones, bounces, the action-group frequencies, the mean
    policy over the groups, the mean walk shares of C (theta < 0 / > 0 halves), L1, L2 and A's seven blocks, and the
    mean map equation D of the visited frames' walk (every 5th frame)."""
    a = copy.deepcopy(agent)
    a.rng = rng
    n = set_readout(a, cond)
    env, rows = make_env(cond, max_steps, env_kw), []
    ctrl = np.flatnonzero(a.ctrl)
    neg = np.zeros(len(a.m), bool)
    neg[ctrl[:len(ctrl) // 2]] = True
    aidx = np.flatnonzero(np.isin(a.m, np.flatnonzero(a.roles == "A")))
    blk = np.full(len(a.m), -1)
    blk[aidx] = np.arange(len(aidx)) * N_BLOCKS // len(aidx)
    for _ in range(episodes):
        o, info = env.reset(seed=int(a.rng.integers(1 << 30)))
        R, done, t = 0.0, False, 0
        acts, P, sh, Ds, band, ang, stones, bounces = np.zeros(n), [], [], [], 0, [], 0, 0
        while not done:
            pi, _, act = a.frame(a.stim(o))
            P.append(core.policy(np.bincount(a.mr, pi, a.Kr), a.rroles, a.beta))
            sh.append(np.r_[pi[neg].sum(), pi[a.ctrl & ~neg].sum(), [pi[a.m == k].sum() for k in
                                                                     np.flatnonzero(a.roles == "L")],
                            np.bincount(blk[aidx], pi[aidx], N_BLOCKS)])
            if t % 5 == 0:
                p, q, _, _ = core.module_stats(a.W, pi, a.m, a.K)
                Ds.append(core.map_equation(p, q, pi))
            o, r, term, trunc, info = env.step(act)
            R, done, t = R + r, term or trunc, t + 1
            acts[act] += 1
            band, stones, bounces = band + info["in_band"], stones + info["stone"], bounces + info["bounce"]
            ang.append(abs(float(o[0])))
        rows.append(dict(ret=R, length=t, side=info["side"], in_band=band / t, abs_theta_deg=math.degrees(np.mean(ang)),
                         stones=stones, bounces=bounces, actions=(acts / t).tolist(), policy=np.mean(P, 0).tolist(),
                         shares=np.mean(sh, 0).tolist(), D=float(np.mean(Ds))))
    rets = [r["ret"] for r in rows]
    labels = ["C(theta<0)", "C(theta>0)", *(f"L{i + 1}" for i in range(int((a.roles == "L").sum()))),
              *(f"A {b}" for b in BLOCKS)]
    acts = ["none", "push weak", "push med", "push strong"] if cond == "R" else list(BLOCKS)
    return dict(condition=cond, episodes=rows, mean=float(np.mean(rets)), sd=float(np.std(rets)),
                share_labels=labels, action_labels=acts, held_out=a.evaluate())


def evaluate_plan(path, plan, episodes):
    z = np.load(path, allow_pickle=False)
    seed = json.loads(str(z["config"]))["seed"]
    out = []
    for net in plan.split(";"):
        ep, conds = net.split(":")
        agent, max_steps, env_kw = load_agent(path, int(ep))
        for i, cond in enumerate(conds.split(",")):
            assert cond in ENVS, cond
            r = eval_condition(agent, cond, episodes, np.random.default_rng((seed, EVAL_SEED, int(ep), i)), max_steps,
                               env_kw)
            out.append(dict(network_episode=int(ep), **r))
            print(f"network ep {ep} on {cond}: return {r['mean']:.1f} +- {r['sd']:.1f}, in band "
                  f"{np.mean([e['in_band'] for e in r['episodes']]):.2f}, length "
                  f"{np.mean([e['length'] for e in r['episodes']]):.0f} over {episodes}", flush=True)
    return dict(model=str(path), seed=seed, episodes=episodes, plan=plan, band_deg=math.degrees(BAND), results=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--phases", default=PHASES)
    t.add_argument("--lam", type=float, default=0.05)
    t.add_argument("--p-cross", type=float, default=0.05)
    t.add_argument("--max-steps", type=int, default=2000)
    t.add_argument("--a-split", type=int, choices=sorted(A_SPLITS), default=1,
                   help="A as 1 community, 3 (none / L / R) or 7 (the blocks); cross-community wiring --p-cross")
    t.add_argument("--latents", type=int, choices=LATENT_OPTS, default=2, help="2: L1, L2 (16 each); 0: no latents")
    t.add_argument("--engine", choices=("flow", "relu"), default="flow",
                   help="flow: the linear walk; relu: threshold-linear rates (mapstdp.relu), rule v4")
    t.add_argument("--relu-theta", type=float, default=1.0, help="relu: threshold in units of alpha / N")
    t.add_argument("--shaping", choices=("none", "angle"), default="none",
                   help="angle: potential-based shaping c (gamma Phi(s') - Phi(s)), Phi = 1 - |theta| / 90 deg")
    t.add_argument("--shaping-c", type=float, default=1.0)
    t.add_argument("--shaping-gamma", type=float, default=1.0, help="gamma of the shaping term (1: exact telescoping)")
    t.add_argument("--start", type=float, nargs=2, default=(50.0, 80.0), metavar=("LO", "HI"),
                   help="|theta0| range in degrees (default 50 80)")
    t.add_argument("--route", choices=tuple(ROUTES), default="std",
                   help="noCA: no controller -> action synapses, controller -> latents at 0.6 (needs --latents 2)")
    t.add_argument("--exempt-la", action="store_true",
                   help="the map term also leaves latent -> action synapses alone (routing 'exempt_LA')")
    t.add_argument("--out", default=None)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--plan", default=PLAN)
    e.add_argument("--episodes", type=int, default=50)
    a = ap.parse_args()
    if a.cmd == "train":
        out = pathlib.Path(a.out) if a.out else HERE / "results" / regime(a.lam, a.p_cross, a.phases, a.a_split,
                                                                               a.latents, a.engine, a.relu_theta,
                                                                               a.shaping, a.shaping_c, a.start,
                                                                               a.route, a.exempt_la)
        eng = dict(backend="relu", rule="v4", relu={"theta": a.relu_theta}) if a.engine == "relu" else {}
        cfg = Config(task=task_name(a.a_split, a.latents, a.route), seed=a.seed, lam=a.lam, p_cross=a.p_cross,
                     routing="exempt_LA" if a.exempt_la else "exempt", **(V4 | eng))
        env_kw = dict(shaping=a.shaping, shaping_c=a.shaping_c, gamma=a.shaping_gamma) if a.shaping != "none" else {}
        if tuple(a.start) != (50.0, 80.0):
            env_kw["start"] = list(a.start)
        train(cfg, parse_phases(a.phases), out, a.max_steps, env_kw)
    else:
        path = pathlib.Path(a.model)
        (path.parent / f"eval_{path.stem}.json").write_text(json.dumps(evaluate_plan(path, a.plan, a.episodes)))


if __name__ == "__main__":
    main()
