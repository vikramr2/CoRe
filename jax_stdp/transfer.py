"""The transfer test (transfer_test/) on the JAX agent: the same source networks, conditions, arms, frozen test and
output files as transfer_test.run, with every run of a condition (4 arms x 5 seeds = 20 runs) stepped together in one
jitted vmap. Run from the repo root:
  python -m jax_stdp.transfer source [--seeds 0 1 2 3 4]           5 source networks (CartPole, 1500 episodes)
  python -m jax_stdp.transfer run [--only COND ...] [--arms ...]   transfer batches (one per condition, plus cont)
  python -m jax_stdp.transfer status
  python -m jax_stdp.transfer select [--top 5] [--min-frozen 475]  rank the source networks by their frozen test
      (mean episode length over 50 episodes) and write <source-dir>/selected.json with the best --top seeds; run
      then takes --seeds-file <source-dir>/selected.json
Common options: --out DIR (default transfer_test/results_jax), --source-dir DIR (the source networks the transfer arms
start from; default <out>/source), --chunk 500, --x64, --platform cpu|gpu|metal|auto.
Analysis: python -m transfer_test.analysis --results transfer_test/results_jax
Resumable per batch: a (condition) batch whose runs all have result files is skipped; an interrupted batch restarts.

Per frame, as transfer_test.run (models/helpers/agent.Agent.episode, flow v4 path): pre-TD updates on the frame's walk
(eligibility, map term with the run's lambda, homeostasis), env step, next frame on the post-pre-TD W, critic (r_f =
the env reward), task term. Sealed runs put every weight outside controller -> latent back to its starting value after
the pre-TD updates and after the task term (transfer_test.run.SealedAgent). Initial networks and the sealed mask come
from the NumPy agents, so a seed gives the same W and mask."""
import argparse
import dataclasses
import functools
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import core
from . import transfer_envs as TE
from .agent import _loop

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "transfer_test" / "results_jax"
ARMS = ("T", "Toff", "sealed", "S", "Tst", "Tstoff", "S2")


@dataclasses.dataclass(frozen=True)
class Hyper:
    eta: float = 5.0
    eta_tau: float = core.ETA_TAU
    td_norm: float = 0.04
    beta0: float = 1.0
    beta_kappa: float = 0.01
    beta_max: float = 16.0
    gamma: float = 0.99


def build(cond, arm, seed):
    """NumPy agent of one run (transfer_test.run.build_agent without the source W) and the shape spec."""
    from mapstdp.core import route_pairs
    from models.basic import Agent, Config
    from transfer_test.run import P_CROSS, SEED2_OFFSET, V4, SealedAgent, lam_of, task_name
    cfg = Config(task=task_name(cond), seed=seed + (SEED2_OFFSET if arm == "S2" else 0), lam=lam_of(arm),
                 p_cross=P_CROSS, **V4)
    ag = (SealedAgent if arm == "sealed" else Agent)(cfg)
    a0 = int(np.flatnonzero(ag.roles == "A")[0])
    spec = dict(H=np.eye(ag.K)[ag.m], route=route_pairs(ag.roles), isA=ag.roles == "A", a0=a0, n_act=2,
                ctrl=np.flatnonzero(ag.ctrl), N=len(ag.m))
    return cfg, ag, spec


class Batch:
    """Static spec + jitted batched train / frozen test for the runs of one condition."""

    def __init__(self, cond, spec, hp, dtype=jnp.float32):
        self.env, self.hp, self.dtype = TE.make(cond), hp, dtype
        self.H = jnp.asarray(spec["H"], dtype)
        self.route, self.isA = jnp.asarray(spec["route"]), jnp.asarray(spec["isA"])
        self.a0, self.n_act, self.N = spec["a0"], spec["n_act"], spec["N"]
        self.ctrl = jnp.asarray(spec["ctrl"])

    def frames(self, W, envs, beta, keys):
        """Walks, actions and critic features of M frames at once (envs: env states stacked on axis 0)."""
        V = jax.vmap(lambda st: TE.grid_stimulus(self.env.encode(self.env.obs(st)), self.ctrl, self.N))(envs).T
        V = V.astype(self.dtype)
        T = core.transition(W)
        Pi = V
        for _ in range(core.N_HOPS):
            Pi = (1 - core.ALPHA) * T @ Pi + core.ALPHA * V
        P = jax.vmap(lambda p: core.policy(p, self.isA, beta), in_axes=1)(self.H.T @ Pi)
        P = P[:, self.a0:self.a0 + self.n_act]
        acts = jax.vmap(lambda k, p: jax.random.choice(k, self.n_act, p=p))(keys, P)
        X = Pi[self.ctrl] / Pi[self.ctrl].sum(0)
        return Pi.T, acts, X.T

    def init_state(self, W0, mask, free, lam, key, n_ep, every, beta):
        hp, dt = self.hp, self.dtype
        k0, k1, k2 = jax.random.split(key, 3)
        env = jax.tree_util.tree_map(lambda x: x.astype(dt) if x.dtype.kind == "f" else x, self.env.reset(k0))
        W0 = jnp.asarray(W0, dt)
        beta = jnp.asarray(beta, dt)
        pi, a, x = self.frames(W0, jax.tree_util.tree_map(lambda v: v[None], env), beta, k1[None])
        n_snap = n_ep // every + 1
        z = jnp.zeros((), dt)
        return dict(W=W0, W0=W0, mask=jnp.asarray(mask), free=jnp.asarray(free), lam=jnp.asarray(lam, dt),
                    u=jnp.zeros(len(self.ctrl), dt), e=jnp.zeros((self.N, self.N), dt), pi=pi[0], a=a[0], x=x[0],
                    td_ms=jnp.asarray(hp.td_norm ** 2, dt), beta=beta, r_fast=z, r_slow=z, r_var=z,
                    has_r=jnp.zeros((), bool), ep=jnp.zeros((), jnp.int32), R=z, succ=jnp.zeros((), bool),
                    fell=jnp.zeros((), bool), stones=jnp.zeros((), jnp.int32), env=env, key=k2,
                    frames=jnp.zeros((), jnp.int32), returns=jnp.zeros(n_ep, dt),
                    lengths=jnp.zeros(n_ep, jnp.int32), success=jnp.zeros(n_ep, bool), fells=jnp.zeros(n_ep, bool),
                    nstones=jnp.zeros(n_ep, jnp.int32), snaps=jnp.zeros((n_snap, self.N, self.N), dt).at[0].set(W0),
                    betas=jnp.zeros(n_snap, dt).at[0].set(beta))

    def step(self, s, n_ep, every, learn=True):
        hp, dt = self.hp, self.dtype
        key, k_env, k_reset, k_a1, k_a2 = jax.random.split(s["key"], 5)
        W, e, pi, a = s["W"], s["e"], s["pi"], s["a"]

        def seal(W):
            return jnp.where(s["free"], W, s["W0"])
        if learn:  # pre-TD updates on the current frame's walk
            kappa = core.transition(W) * pi
            p, q, _ = core.module_stats(W, pi, self.H)
            e = core.eligibility_step(e, W, kappa, pi, self.H, self.isA, self.a0 + a, s["beta"])
            W = core.structural_update(W, s["mask"], core.modulator(p, q, self.route), kappa, self.H, s["lam"])
            W = seal(core.homeostasis_update(W, s["mask"], kappa))
        env, r, term, trunc, info = self.env.step(k_env, s["env"], a)
        env = jax.tree_util.tree_map(lambda x, y: x.astype(y.dtype), env, s["env"])
        r = r.astype(dt)
        done = term | trunc
        R = s["R"] + r
        succ, fell = s["succ"] | info["success"], s["fell"] | info["fell"]
        stones = s["stones"] + info["stone"].astype(jnp.int32)
        ep = s["ep"]
        beta, r_fast, r_slow, r_var, has_r = s["beta"], s["r_fast"], s["r_slow"], s["r_var"], s["has_r"]
        if learn and hp.beta_kappa:
            rf = r_fast + (R - r_fast) / core.BETA_TAU_F
            rv = r_var + ((R - r_slow) ** 2 - r_var) / core.BETA_TAU_S
            rs = r_slow + (R - r_slow) / core.BETA_TAU_S
            zz = jnp.clip((rf - rs) / jnp.sqrt(rv + 1e-12), -2, 2)
            b2 = jnp.where(ep >= core.BETA_TAU_F, jnp.clip(beta * jnp.exp(hp.beta_kappa * zz), hp.beta0, hp.beta_max),
                           beta)
            nb = (jnp.where(has_r, b2, beta), jnp.where(has_r, rf, R), jnp.where(has_r, rs, R),
                  jnp.where(has_r, rv, 0.0), jnp.ones((), bool))
            beta, r_fast, r_slow, r_var, has_r = (jnp.where(done, x, y).astype(y.dtype) for x, y in
                                                  zip(nb, (beta, r_fast, r_slow, r_var, has_r)))
        env0 = jax.tree_util.tree_map(lambda x, y: x.astype(y.dtype), self.env.reset(k_reset), s["env"])
        both = jax.tree_util.tree_map(lambda x, y: jnp.stack([x, y]), env, env0)
        Pi, acts, X = self.frames(W, both, beta, jnp.stack([k_a1, k_a2]))
        u, td_ms = s["u"], s["td_ms"]
        if learn:
            delta = r + jnp.where(term, 0.0, hp.gamma * u @ X[0]) - u @ s["x"]
            u = u + core.ETA_V * delta * s["x"] / (s["x"] @ s["x"])
            td_ms = td_ms + (delta ** 2 - td_ms) / core.TD_TAU
            d_task = delta * hp.td_norm / jnp.sqrt(td_ms)
            eta_e = hp.eta / (1 + s["ep"] / hp.eta_tau)
            W = seal(core.clip_weights(W + eta_e * d_task * e, s["mask"]))
        t_len = env["t"]
        rec = lambda arr, v: jnp.where(done, arr.at[ep].set(v), arr)  # noqa: E731
        ep1 = ep + done.astype(jnp.int32)
        snap = done & (ep1 % every == 0) & learn
        si = jnp.minimum(ep1 // every, s["snaps"].shape[0] - 1)
        new = dict(W=W, W0=s["W0"], mask=s["mask"], free=s["free"], lam=s["lam"], u=u,
                   e=jnp.where(done, jnp.zeros_like(e), e), pi=jnp.where(done, Pi[1], Pi[0]),
                   a=jnp.where(done, acts[1], acts[0]), x=jnp.where(done, X[1], X[0]), td_ms=td_ms, beta=beta,
                   r_fast=r_fast, r_slow=r_slow, r_var=r_var, has_r=has_r, ep=ep1, R=jnp.where(done, 0.0, R).astype(dt),
                   succ=succ & ~done, fell=fell & ~done, stones=jnp.where(done, 0, stones),
                   env=jax.tree_util.tree_map(lambda x, y: jnp.where(done, x, y), env0, env), key=key,
                   frames=s["frames"] + 1, returns=rec(s["returns"], R), lengths=rec(s["lengths"], t_len),
                   success=rec(s["success"], succ), fells=rec(s["fells"], fell), nstones=rec(s["nstones"], stones),
                   snaps=jnp.where(snap, s["snaps"].at[si].set(W), s["snaps"]),
                   betas=jnp.where(snap, s["betas"].at[si].set(beta), s["betas"]))
        finished = s["ep"] >= n_ep
        return jax.tree_util.tree_map(lambda old, nw: jnp.where(finished, old, nw), s, new)

    @functools.partial(jax.jit, static_argnums=(0, 2, 3, 4, 5))
    def chunk(self, S, n_ep, every, length, learn):
        f = jax.vmap(lambda s: self.step(s, n_ep, every, learn))

        def body(S, _):
            return f(S), None
        S, _ = jax.lax.scan(body, S, None, length=length)
        return S


def source_net(source_dir, seed):
    z = np.load(source_dir / f"s{seed}.npz", allow_pickle=False)
    last = max(int(k[4:]) for k in z.files if k.startswith("W_ep"))
    return z[f"W_ep{last}"].astype(float), float(z[f"beta_ep{last}"]), z["mask"]


def run_batch(cond, runs, source_dir, hp, n_ep, every, eval_episodes, chunk, dtype, log):
    """runs: [(arm, seed)] on condition cond (arm 'source' / 'cont' on cond 'cartpole'). Trains, then the frozen test
    on the final W and beta. Returns the trained and tested batches (numpy) and the built NumPy agents."""
    built = [build(cond, "S" if arm == "source" else arm, seed) for arm, seed in runs]
    spec = built[0][2]
    for _, _, sp in built[1:]:
        assert (sp["H"] == spec["H"]).all()
    B = Batch(cond, spec, hp, dtype)
    S = []
    for i, ((arm, seed), (cfg, ag, _)) in enumerate(zip(runs, built)):
        W0, beta = ag.W, hp.beta0
        if arm in ("T", "Toff", "sealed", "cont"):
            W0, beta, mask = source_net(source_dir, seed)
            assert (mask == ag.mask).all(), "source layout differs"
        if arm in ("Tst", "Tstoff"):  # structure only: surviving synapses, fresh magnitudes, beta reset
            from transfer_test.run import structure_only
            W, _, mask = source_net(source_dir, seed)
            assert (mask == ag.mask).all(), "source layout differs"
            W0 = structure_only(W, ag.mask, seed)
        free = np.ones_like(ag.mask)
        if arm == "sealed":
            ag.W = W0
            ag.seal()
            free = ag.plastic | ~ag.mask
        S.append(B.init_state(W0, ag.mask, free, cfg.lam, jax.random.PRNGKey(seed * 1000 + i), n_ep, every, beta))
    S = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *S)
    t0 = time.perf_counter()
    train = _loop(B, S, n_ep, every, chunk, True,
                  lambda m: log(f"  [{cond}] {m}, {(time.perf_counter() - t0) / 60:.1f} min"))
    from transfer_test.run import FROZEN_SEED
    E = [B.init_state(train["W"][i], train["mask"][i], train["free"][i], train["lam"][i],
                      jax.random.PRNGKey(FROZEN_SEED * 1000 + seed * 10 + i), eval_episodes, eval_episodes,
                      train["beta"][i]) for i, (_, seed) in enumerate(runs)]
    E = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *E)
    ev = _loop(B, E, eval_episodes, eval_episodes, chunk, False, lambda m: None)
    log(f"  [{cond}] trained and tested {len(runs)} runs in {(time.perf_counter() - t0) / 60:.1f} min")
    return train, ev, built


def episodes(b, i, n, cond):
    """Per-episode records. CartPole (source, cont): the return is Gymnasium's (+1 per step = the length), as the NumPy
    agent's episode() returns it; r_f (-1 on failure) is what the critic sees."""
    return [dict(ret=float(b["lengths"][i][k] if cond == "cartpole" else b["returns"][i][k]),
                 length=int(b["lengths"][i][k]), success=bool(b["success"][i][k]), fell=bool(b["fells"][i][k]),
                 stones=int(b["nstones"][i][k])) for k in range(n)]


def write(out, cond, arm, seed, i, train, ev, built, n_ep, every, eval_episodes, minutes):
    """transfer_test.run's files (s<seed>.json / .npz), so transfer_test.analysis reads them unchanged."""
    cfg, ag, _ = built[i]
    d = out / ("source" if arm == "source" else f"{cond}/{arm}")
    d.mkdir(parents=True, exist_ok=True)
    n_snap = n_ep // every + 1
    snaps = {f"W_ep{j * every}": train["snaps"][i][j].astype(np.float64) for j in range(n_snap)}
    snaps |= {f"beta_ep{j * every}": np.asarray(train["betas"][i][j], float) for j in range(n_snap)}
    np.savez_compressed(d / f"s{seed}.npz", **snaps, mask=ag.mask, m=ag.m, roles=ag.roles,
                        u=train["u"][i].astype(np.float64), config=json.dumps(dataclasses.asdict(cfg)))
    res = dict(phase="source" if arm == "source" else "transfer", cond=cond, arm=arm, seed=seed, lam=cfg.lam,
               p_cross=cfg.p_cross, episodes=n_ep, every=every, episodes_log=episodes(train, i, n_ep, cond),
               evals=[dict(episode=j * every, beta=float(train["betas"][i][j])) for j in range(n_snap)],
               frozen=episodes(ev, i, eval_episodes, cond), frames=int(train["frames"][i]), resumes=0, minutes=minutes,
               config=dataclasses.asdict(cfg), engine="jax")
    (d / f"s{seed}.json").write_text(json.dumps(res))


def done(out, cond, arm, seed):
    return (out / ("source" if arm == "source" else f"{cond}/{arm}") / f"s{seed}.json").exists()


def batches(a):
    """[(cond, runs, n_ep, every)] of the command."""
    from transfer_test.envs import CONDS
    from transfer_test.run import EPIS, EVERY, SOURCE_EPIS, SOURCE_EVERY
    if a.cmd == "source":
        return [("cartpole", [("source", s) for s in a.seeds], a.episodes or SOURCE_EPIS, a.every or SOURCE_EVERY)]
    n, ev = a.episodes or EPIS, a.every or EVERY
    out = [(c, [(arm, s) for arm in a.arms if arm != "cont" for s in a.seeds], n, ev) for c in (a.only or list(CONDS))]
    if "cont" in a.arms:
        out.append(("cartpole", [("cont", s) for s in a.seeds], n, ev))
    return [b for b in out if b[1]]


def select(src, top, min_frozen):
    """Rank the source networks in src by their frozen test (mean episode length; ties: last-100 training length)
    and write src/selected.json with the best `top` seeds."""
    rows = []
    for p in sorted(src.glob("s*.json")):
        j = json.loads(p.read_text())
        fz = float(np.mean([e["length"] for e in j["frozen"]]))
        tr = float(np.mean([e["length"] for e in j["episodes_log"][-100:]]))
        rows.append(dict(seed=int(p.stem[1:]), frozen=fz, train_last100=tr))
    if not rows:
        raise SystemExit(f"select: no finished source networks (s<seed>.json) in {src}")
    rows.sort(key=lambda r: (-r["frozen"], -r["train_last100"]))
    for r in rows:
        print(f"seed {r['seed']:4d}  frozen length {r['frozen']:6.1f}  training (last 100) {r['train_last100']:6.1f}"
              + ("" if r["frozen"] >= min_frozen else "  (below --min-frozen)"))
    best = rows[:top]
    (src / "selected.json").write_text(json.dumps(dict(seeds=[r["seed"] for r in best], ranking=rows,
                                                       min_frozen=min_frozen)))
    n_ok = sum(r["frozen"] >= min_frozen for r in best)
    print(f"selected seeds {[r['seed'] for r in best]} ({n_ok}/{len(best)} at or above {min_frozen:g}) -> "
          f"{src / 'selected.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("source", "run", "status", "select"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds-file", default=None, help="a select output (JSON with 'seeds'); overrides --seeds")
    ap.add_argument("--top", type=int, default=5, help="select: how many source networks to keep")
    ap.add_argument("--min-frozen", type=float, default=475.0,
                    help="select: frozen-test mean episode length a source should reach (reported, not enforced)")
    ap.add_argument("--only", nargs="+", default=None, choices=list(TE.MAKERS)[1:],
                    help="conditions (transfer_test.envs.CONDS)")
    ap.add_argument("--arms", nargs="+", choices=(*ARMS, "cont"), default=[*ARMS, "cont"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--source-dir", default=None, help="source networks (default <out>/source)")
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=None, help="override the episode count (tests)")
    ap.add_argument("--every", type=int, default=None, help="override the snapshot interval (tests)")
    ap.add_argument("--chunk", type=int, default=500, help="frames per jitted call")
    ap.add_argument("--x64", action="store_true", help="float64 (CPU / CUDA; not on Metal)")
    ap.add_argument("--platform", choices=("cpu", "gpu", "metal", "auto"), default="cpu")
    a = ap.parse_args()
    if a.platform != "auto":
        jax.config.update("jax_platforms", {"gpu": "cuda", "metal": "METAL"}.get(a.platform, a.platform))
    if a.x64:
        jax.config.update("jax_enable_x64", True)
    out = pathlib.Path(a.out)
    src = pathlib.Path(a.source_dir) if a.source_dir else out / "source"
    if a.cmd == "select":
        select(src, a.top, a.min_frozen)
        return
    if a.seeds_file:
        a.seeds = json.loads(pathlib.Path(a.seeds_file).read_text())["seeds"]
    bs = batches(a if a.cmd != "status" else argparse.Namespace(**{**vars(a), "cmd": "run"}))
    if a.cmd == "status":
        bs = batches(argparse.Namespace(**{**vars(a), "cmd": "source"})) + bs
        for cond, runs, *_ in bs:
            n = sum(done(out, cond, arm, s) for arm, s in runs)
            label = {"source": "source (CartPole)", "cont": "cont (CartPole)"}.get(runs[0][0], cond)
            print(f"{label:18s} {n}/{len(runs)} runs done")
        return
    dtype = jnp.float64 if a.x64 else jnp.float32
    print(f"JAX devices: {jax.devices()}; dtype {dtype.__name__}; output {out}", flush=True)
    for cond, runs, n_ep, every in bs:
        runs = [r for r in runs if not done(out, cond, *r)]
        if not runs:
            continue
        need = [s for arm, s in runs if arm in ("T", "Toff", "sealed", "cont", "Tst", "Tstoff")
                and not (src / f"s{s}.npz").exists()]
        if need:
            print(f"{cond}: skipped, no source network for seeds {sorted(set(need))} in {src}", flush=True)
            continue
        print(f"{cond}: {len(runs)} runs ({', '.join(sorted({arm for arm, _ in runs}))})", flush=True)
        t0 = time.perf_counter()
        train, ev, built = run_batch(cond, runs, src, Hyper(), n_ep, every, a.eval_episodes, a.chunk, dtype,
                                     lambda m: print(m, flush=True))
        mins = (time.perf_counter() - t0) / 60
        for i, (arm, s) in enumerate(runs):
            write(out, cond, arm, s, i, train, ev, built, n_ep, every, a.eval_episodes, mins)


if __name__ == "__main__":
    main()
