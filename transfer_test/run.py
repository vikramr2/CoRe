"""Transfer test: does a CartPole-trained network keep its communities (L1, L2, A1, A2 and the links between them) when
it is trained on a new two-action task? (README.md). Run from the repo root:

  python -m transfer_test.run source --seed S [--episodes 1500] [--every 250]
      Phase 0: model v4, flow, dynamic regime (lambda 0.05), on CartPole-v1 (r_f = -1 on failure)
      -> results/source/s<S>.npz (W_ep<k>, beta_ep<k>, mask, m, roles, u, config), results/source/s<S>.json
  python -m transfer_test.run transfer --seed S --cond COND --arm ARM [--episodes 1000] [--every 100]
      Phase 1 on condition COND (envs.CONDS; 'cartpole' for arm cont) with arm
        T       the source network's final W and beta, map term on (lambda 0.05)
        Tst     structure only: the source's surviving synapses (W > STRUCT_THRESH) with fresh magnitudes
                U(0.5, 1.5), pruned synapses at the floor, beta reset (structure_only); map term on
        Tstoff  as Tst, map term off (lambda 0)
        S2      a fresh network from another seed (seed + SEED2_OFFSET): from scratch without the source's start
        Toff    the source network, map term off (lambda 0)
        sealed  the source network, every weight frozen except controller -> latent synapses (lambda 0.05)
        S       a fresh network (the source's initialisation: same seed), lambda 0.05: from scratch
        cont    the source network on CartPole-v1 itself (COND 'cartpole'): the drift of continued training
      -> results/<COND>/<ARM>/s<S>.npz (W_ep<k>, beta_ep<k>, ...), .json (per-episode return, length, success, fell,
         stones; diagnostics per snapshot; the frozen test)
Every run checkpoints at each snapshot (s<S>.ckpt.npz) and resumes from it.

Transfer arms start from the source's final W and beta and a fresh agent otherwise: critic u = 0, eligibility 0, the
TD normaliser at its reference, the adaptive-beta running returns empty, and the episode counter at 0 (so the task rate
eta / (1 + ep / 300) restarts at eta, as in S). The controller's 36 neurons keep their synapses; only their receptive
fields change to the new task's two variables (envs.ENCODERS; identical for the CartPole variants)."""
import argparse
import copy
import dataclasses
import json
import pathlib
import time

import gymnasium as gym
import numpy as np

from mapstdp import core
from models.basic import Agent, Config, load_checkpoint, save_checkpoint
from models.helpers import tasks
from models.helpers.tasks import Task

from . import envs as E

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
V4 = dict(backend="flow", rule="emergent", td_norm=0.04, p_cc=0.0, beta_kappa=0.01, beta_max=16.0, eta=5.0)
LAM, P_CROSS = 0.05, 0.05
ARMS = ("T", "Toff", "sealed", "S", "cont", "Tst", "Tstoff", "S2")
STRUCT_THRESH, STRUCT_SEED, SEED2_OFFSET = 2e-3, 4242, 1000  # Tst: surviving synapse = W > 2 x the weight floor
SOURCE_EPIS, SOURCE_EVERY, EPIS, EVERY = 1500, 250, 1000, 100
FROZEN_EPIS, FROZEN_SEED = 50, 6113


@dataclasses.dataclass
class TransferTask(Task):
    """A transfer condition: CartPole's module sizes and roles (C 36, L1, L2, A1, A2 of 16), the condition's encoder;
    r_f is the environment's reward unchanged (envs module doc)."""
    cond: str = ""

    def stim(self, o, m, roles):
        if self.cond.startswith("cp_"):
            return core.cartpole_stimulus(o, m, roles)
        return E.grid_stimulus(E.encoder_of(self.cond)(o), m, roles)


for _c in E.CONDS:
    tasks.ALL_TASKS[f"Transfer_{_c}"] = TransferTask(E.ENV_IDS[_c], 2, 36, EPIS, lambda r, term: float(r), "transfer",
                                                     cond=_c)


def task_name(cond):
    return "CartPole" if cond == "cartpole" else f"Transfer_{cond}"


class Recorder(gym.Wrapper):
    """Per-episode length, success, failure and stone counts (the agent's episode() returns only the return)."""

    def reset(self, **kw):
        self.ep = dict(length=0, success=False, fell=False, stones=0)
        return self.env.reset(**kw)

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        e = self.ep
        e["length"] += 1
        e["success"] |= bool(info.get("success", False))
        e["fell"] |= bool(info.get("fell", term if self.cond == "cartpole" else False))
        e["stones"] += int(info.get("stone", False))
        return o, r, term, trunc, info


def make_env(cond):
    env = Recorder(gym.make("CartPole-v1") if cond == "cartpole" else gym.make(E.ENV_IDS[cond]))
    env.cond = cond
    return env


class SealedAgent(Agent):
    """Every weight frozen at W0 except the controller -> latent synapses (rows L, columns C): the structural,
    homeostatic and task terms are computed as usual, then the frozen entries are put back."""

    def seal(self):
        L, C = self.roles[self.m] == "L", self.roles[self.m] == "C"
        self.plastic = self.mask & L[:, None] & C[None, :]
        self.W0 = self.W.copy()

    def _restore(self):
        self.W = np.where(self.plastic, self.W, self.W0)

    def pre_td_updates(self, pi, kappa, a, e):
        e = super().pre_td_updates(pi, kappa, a, e)
        self._restore()
        return e

    def task_step(self, e, delta):
        d = super().task_step(e, delta)
        self._restore()
        return d


def source_path(seed):
    return RESULTS / "source" / f"s{seed}.npz"


def structure_only(W, mask, seed, wmin=1e-3):
    """The source's learned structure without its weight magnitudes: synapses with W > STRUCT_THRESH (the ones the
    map term did not prune) get fresh weights U(0.5, 1.5) from the stream (seed, STRUCT_SEED); pruned synapses stay
    in the mask at the floor wmin (so they can regrow); each column is scaled so that d_j = 1 (survivors take
    1 - n_pruned wmin)."""
    rng = np.random.default_rng((seed, STRUCT_SEED))
    alive = mask & (W > STRUCT_THRESH)
    out = np.where(mask, wmin, 0.0)
    fresh = np.where(alive, rng.uniform(0.5, 1.5, W.shape), 0.0)
    budget = np.maximum(1.0 - (mask & ~alive).sum(0) * wmin, 0.0)
    s = fresh.sum(0)
    out = np.where(alive, fresh * np.where(s > 0, budget / np.maximum(s, 1e-300), 0.0), out)
    return np.where(mask, np.clip(out, wmin, 1.0), 0.0)


def lam_of(arm):
    return 0.0 if arm in ("Toff", "Tstoff") else LAM


def build_agent(seed, cond, arm):
    cfg = Config(task=task_name(cond), seed=seed + (SEED2_OFFSET if arm == "S2" else 0), lam=lam_of(arm),
                 p_cross=P_CROSS, **V4)
    agent = (SealedAgent if arm == "sealed" else Agent)(cfg)
    if arm in ("T", "Toff", "sealed", "cont"):
        z = np.load(source_path(seed), allow_pickle=False)
        assert (z["mask"] == agent.mask).all() and (z["m"] == agent.m).all(), "source layout differs"
        last = max(int(k[4:]) for k in z.files if k.startswith("W_ep"))
        agent.W, agent.beta = z[f"W_ep{last}"].astype(float), float(z[f"beta_ep{last}"])
    if arm in ("Tst", "Tstoff"):
        z = np.load(source_path(seed), allow_pickle=False)
        assert (z["mask"] == agent.mask).all(), "source layout differs"
        last = max(int(k[4:]) for k in z.files if k.startswith("W_ep"))
        agent.W = structure_only(z[f"W_ep{last}"].astype(float), agent.mask, seed)
    if arm == "sealed":
        agent.seal()
    return agent, cfg


def frozen_test(agent, cond, n=FROZEN_EPIS):
    """n episodes on the final network with no learning (W, critic, beta fixed; frames from the policy at beta),
    streams from (seed, FROZEN_SEED)."""
    a = copy.deepcopy(agent)
    a.rng = np.random.default_rng((a.cfg.seed, FROZEN_SEED))
    env, rows = make_env(cond), []
    for _ in range(n):
        o, _ = env.reset(seed=int(a.rng.integers(1 << 30)))
        R, done = 0.0, False
        while not done:
            o, r, term, trunc, _ = env.step(a.frame(a.stim(o))[2])
            R, done = R + r, term or trunc
        rows.append(dict(ret=float(R), **env.ep))
    return rows


def train(agent, cfg, cond, episodes, every, out, stem, meta):
    out.mkdir(parents=True, exist_ok=True)
    fn, ck = out / f"{stem}.json", out / f"{stem}.ckpt.npz"
    env = make_env(cond)
    if ck.exists():
        returns, evals, snaps, resumes, wall = load_checkpoint(ck, agent)
        if isinstance(agent, SealedAgent):
            agent.W0 = snaps["W_ep0"].astype(float)
        resumes += 1
        print(f"resumed from {ck.name} at episode {len(returns)}", flush=True)
    else:
        returns, resumes, wall = [], 0, 0.0
        evals = [{"episode": 0, "beta": agent.beta, **agent.diagnostics()}]
        snaps = {"W_ep0": agent.W.copy(), "beta_ep0": np.array(agent.beta)}
    t0 = time.perf_counter() - wall
    for ep in range(len(returns) + 1, episodes + 1):
        R = agent.episode(env)
        returns.append(dict(ret=float(R), **env.ep))
        if ep % every == 0:
            snaps[f"W_ep{ep}"], snaps[f"beta_ep{ep}"] = agent.W.copy(), np.array(agent.beta)
            evals.append({"episode": ep, "beta": agent.beta, **agent.diagnostics()})
            last = returns[-every:]
            print(f"ep {ep} return {np.mean([r['ret'] for r in last]):.2f} length "
                  f"{np.mean([r['length'] for r in last]):.0f} success {np.mean([r['success'] for r in last]):.2f} "
                  f"beta {agent.beta:.2f} frames {agent.frames} {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            if ep < episodes:
                save_checkpoint(ck, agent, returns, evals, snaps, resumes, time.perf_counter() - t0)
    frozen = frozen_test(agent, cond)
    res = dict(**meta, seed=cfg.seed, lam=cfg.lam, p_cross=cfg.p_cross, episodes=episodes, every=every,
               episodes_log=returns, evals=evals, frozen=frozen, frames=agent.frames, resumes=resumes,
               minutes=(time.perf_counter() - t0) / 60, config=dataclasses.asdict(cfg))
    fn.write_text(json.dumps(res))
    np.savez_compressed(out / f"{stem}.npz", **{k: np.asarray(x) for k, x in snaps.items()}, mask=agent.mask,
                        m=agent.m, roles=agent.roles, u=agent.u, config=json.dumps(dataclasses.asdict(cfg)))
    ck.unlink(missing_ok=True)
    print(f"done: frozen return {np.mean([r['ret'] for r in frozen]):.2f} length "
          f"{np.mean([r['length'] for r in frozen]):.0f} in {res['minutes']:.1f} min", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("source")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--episodes", type=int, default=SOURCE_EPIS)
    s.add_argument("--every", type=int, default=SOURCE_EVERY)
    t = sub.add_parser("transfer")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--cond", required=True, choices=[*E.CONDS, "cartpole"])
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--episodes", type=int, default=EPIS)
    t.add_argument("--every", type=int, default=EVERY)
    a = ap.parse_args()
    if a.cmd == "source":
        cfg = Config(task="CartPole", seed=a.seed, lam=LAM, p_cross=P_CROSS, **V4)
        train(Agent(cfg), cfg, "cartpole", a.episodes, a.every, RESULTS / "source", f"s{a.seed}",
              dict(phase="source", cond="cartpole", arm="source"))
    else:
        assert (a.arm == "cont") == (a.cond == "cartpole"), "arm cont runs on cond cartpole, and only it"
        assert a.arm in ("S", "S2") or source_path(a.seed).exists(), f"no source network {source_path(a.seed)}"
        agent, cfg = build_agent(a.seed, a.cond, a.arm)
        train(agent, cfg, a.cond, a.episodes, a.every, RESULTS / a.cond / a.arm, f"s{a.seed}",
              dict(phase="transfer", cond=a.cond, arm=a.arm))


if __name__ == "__main__":
    main()
