"""Batched Map-STDP agent (model v4, flow engine) on the pushed stick, in JAX: models/helpers/agent.Agent.episode with
rule v4 (the flow path of rule 'emergent' runs the same update) and initialisation_prelim_test.run's readout.

One run = one network. A batch is any number of runs with the same shapes (same task, A split and latents; p_cross
and the seed only change the initial W and mask), stepped together with vmap inside jit. Per frame, as the NumPy agent:
  pre-TD:  module stats, eligibility (Eq. 4b, readout partition), structural (map) term (Eq. 4, routing exempt),
           homeostasis (Eq. 4d), on the walk pi of the current frame;
  env step with the frame's action;
  next frame: pi' = flow(W, v(o')) on the post-pre-TD W, its action and critic features x' = pi'_C / p'_C;
  critic: delta = r_f + gamma (1 - term) u.x' - u.x, NLMS u update; task term W += eta_e delta' e (td_norm), clipped.
At the end of an episode: the adaptive beta (Eq. 1g), the return, a W snapshot every `every` episodes, a reset and the
first frame of the next episode. Initial networks are built by the NumPy Agent (same seed -> same W and mask)."""
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

from . import core, stick


@dataclasses.dataclass(frozen=True)
class Hyper:
    lam: float = 0.05
    eta: float = 5.0
    eta_tau: float = core.ETA_TAU
    td_norm: float = 0.04
    beta0: float = 1.0
    beta_kappa: float = 0.01
    beta_max: float = 16.0
    gamma: float = 0.99
    reward_scale: float = 0.1  # run.REWARD_SCALE
    max_steps: int = 2000
    shaping_c: float = 0.0
    shaping_gamma: float = 1.0
    start: tuple = (50.0, 80.0)
    route: str = "std"  # initialisation_prelim_test.run.ROUTES: 'noCA' = no C -> A synapses, C -> L at 0.6
    routing: str = "exempt"  # map-term exemptions (core.exempt_pairs): 'exempt' or 'exempt_LA' (also L -> A)


def build(task, p_cross, a_split, latents, seed, lam=0.05, route="std", routing="exempt"):
    """The NumPy agent for one run (initial W, mask, partitions) and the static spec of its shapes."""
    from initialisation_prelim_test.run import V4, set_readout, task_name
    from mapstdp.core import exempt_pairs
    from models.basic import Agent, Config
    cfg = Config(task=task_name(a_split, latents, route), seed=seed, lam=lam, p_cross=p_cross, routing=routing, **V4)
    ag = Agent(cfg)
    n = set_readout(ag, task)
    a0 = int(np.flatnonzero(ag.rroles == "A")[0])
    spec = dict(H=np.eye(ag.K)[ag.m], Hr=np.eye(ag.Kr)[ag.mr], route=exempt_pairs(ag.roles, routing),
                isA=ag.rroles == "A", a0=a0, n_act=n, ctrl=np.flatnonzero(ag.ctrl), N=len(ag.m))
    return cfg, ag, spec


class Batch:
    """Static spec + jitted batched train / evaluate for runs of one shape."""

    def __init__(self, task, spec, hp, dtype=jnp.float32):
        self.task, self.hp, self.dtype = task, hp, dtype
        self.H, self.Hr = jnp.asarray(spec["H"], dtype), jnp.asarray(spec["Hr"], dtype)
        self.route, self.isA = jnp.asarray(spec["route"]), jnp.asarray(spec["isA"])
        self.a0, self.n_act, self.N = spec["a0"], spec["n_act"], spec["N"]
        self.ctrl = jnp.asarray(spec["ctrl"])
        self.F, self.C = (x.astype(dtype) for x in stick.action_table(task))

    # ---- one frame: walk, action, critic features (obs given as a (2, M) batch of columns for M frames at once)
    def frames(self, W, thetas, omegas, beta, keys):
        V = jax.vmap(lambda th, om: stick.stimulus(th, om, self.ctrl, self.N))(thetas, omegas).T  # N x M
        T = core.transition(W)
        Pi = V
        for _ in range(core.N_HOPS):
            Pi = (1 - core.ALPHA) * T @ Pi + core.ALPHA * V
        Pr = self.Hr.T @ Pi  # Kr x M
        P = jax.vmap(lambda p: core.policy(p, self.isA, beta), in_axes=1)(Pr)[:, self.a0:self.a0 + self.n_act]
        acts = jax.vmap(lambda k, p: jax.random.choice(k, self.n_act, p=p))(keys, P)
        X = Pi[self.ctrl] / Pi[self.ctrl].sum(0)
        return Pi.T, acts, X.T  # M x N, M, M x n_ctrl

    def init_state(self, W0, mask, key, n_ep, every, beta=None):
        hp, dt = self.hp, self.dtype
        k0, k1, k2 = jax.random.split(key, 3)
        env = stick.reset(k0, self.task, hp.start)
        W0 = jnp.asarray(W0, dt)
        beta = jnp.asarray(hp.beta0 if beta is None else beta, dt)
        pi, a, x = self.frames(W0, env["theta"][None], env["omega"][None], beta, k1[None])
        n_snap = n_ep // every + 1
        return dict(W=W0, mask=jnp.asarray(mask), u=jnp.zeros(len(self.ctrl), dt), e=jnp.zeros((self.N, self.N), dt),
                    pi=pi[0], a=a[0], x=x[0], td_ms=jnp.asarray(hp.td_norm ** 2, dt), beta=beta,
                    r_fast=jnp.zeros((), dt), r_slow=jnp.zeros((), dt), r_var=jnp.zeros((), dt),
                    has_r=jnp.zeros((), bool), ep=jnp.zeros((), jnp.int32), R=jnp.zeros((), dt),
                    band=jnp.zeros((), jnp.int32), env=env, key=k2, frames=jnp.zeros((), jnp.int32),
                    returns=jnp.zeros(n_ep, dt), in_band=jnp.zeros(n_ep, dt), lengths=jnp.zeros(n_ep, jnp.int32),
                    snaps=jnp.zeros((n_snap, self.N, self.N), dt).at[0].set(W0),
                    betas=jnp.zeros(n_snap, dt).at[0].set(hp.beta0))

    def step(self, s, n_ep, every, learn=True):
        """One frame of one run (learn=False: the frozen test, no plasticity)."""
        hp, dt = self.hp, self.dtype
        key, k_env, k_reset, k_a1, k_a2 = jax.random.split(s["key"], 5)
        W, e, pi, a = s["W"], s["e"], s["pi"], s["a"]
        if learn:  # pre-TD updates on the current frame's walk
            kappa = core.transition(W) * pi
            p, q, _ = core.module_stats(W, pi, self.H)
            e = core.eligibility_step(e, W, kappa, pi, self.Hr, self.isA, self.a0 + a, s["beta"])
            if hp.lam > 0:
                W = core.structural_update(W, s["mask"], core.modulator(p, q, self.route), kappa, self.H, hp.lam)
            W = core.homeostasis_update(W, s["mask"], kappa)
        env, r, term, trunc, info = stick.step(k_env, s["env"], a, self.task, self.F, self.C, hp.max_steps,
                                               hp.shaping_c, hp.shaping_gamma)
        done = term | trunc
        R, band = s["R"] + r, s["band"] + info["in_band"].astype(jnp.int32)
        # ---- episode end: adaptive beta, records, snapshot, reset
        ep = s["ep"]
        beta, r_fast, r_slow, r_var, has_r = s["beta"], s["r_fast"], s["r_slow"], s["r_var"], s["has_r"]
        if learn and hp.beta_kappa:
            rf = r_fast + (R - r_fast) / core.BETA_TAU_F
            rv = r_var + ((R - r_slow) ** 2 - r_var) / core.BETA_TAU_S
            rs = r_slow + (R - r_slow) / core.BETA_TAU_S
            z = jnp.clip((rf - rs) / jnp.sqrt(rv + 1e-12), -2, 2)
            b2 = jnp.where(ep >= core.BETA_TAU_F, jnp.clip(beta * jnp.exp(hp.beta_kappa * z), hp.beta0, hp.beta_max),
                           beta)
            nb = (jnp.where(has_r, b2, beta), jnp.where(has_r, rf, R), jnp.where(has_r, rs, R),
                  jnp.where(has_r, rv, 0.0), jnp.ones((), bool))
            beta, r_fast, r_slow, r_var, has_r = (jnp.where(done, x, y) for x, y in
                                                  zip(nb, (beta, r_fast, r_slow, r_var, has_r)))
        # ---- next frame (pre-task-update W, as the NumPy agent; the new episode's first frame if done), critic, task
        env0 = stick.reset(k_reset, self.task, hp.start)
        th = jnp.stack([env["theta"], env0["theta"]])
        om = jnp.stack([env["omega"], env0["omega"]])
        Pi, acts, X = self.frames(W, th, om, beta, jnp.stack([k_a1, k_a2]))
        u, td_ms = s["u"], s["td_ms"]
        if learn:
            delta = hp.reward_scale * r + jnp.where(term, 0.0, hp.gamma * u @ X[0]) - u @ s["x"]
            u = u + core.ETA_V * delta * s["x"] / (s["x"] @ s["x"])
            td_ms = td_ms + (delta ** 2 - td_ms) / core.TD_TAU
            d_task = delta * hp.td_norm / jnp.sqrt(td_ms)
            eta_e = hp.eta / (1 + s["ep"] / hp.eta_tau)
            W = core.clip_weights(W + eta_e * d_task * e, s["mask"])
        t_len = env["t"]
        returns = jnp.where(done, s["returns"].at[ep].set(R), s["returns"])
        in_band = jnp.where(done, s["in_band"].at[ep].set(band / t_len), s["in_band"])
        lengths = jnp.where(done, s["lengths"].at[ep].set(t_len), s["lengths"])
        ep1 = ep + done.astype(jnp.int32)
        snap = done & (ep1 % every == 0) & learn
        si = jnp.minimum(ep1 // every, s["snaps"].shape[0] - 1)
        snaps = jnp.where(snap, s["snaps"].at[si].set(W), s["snaps"])
        betas = jnp.where(snap, s["betas"].at[si].set(beta), s["betas"])
        new = dict(W=W, mask=s["mask"], u=u, e=jnp.where(done, jnp.zeros_like(e), e),
                   pi=jnp.where(done, Pi[1], Pi[0]), a=jnp.where(done, acts[1], acts[0]),
                   x=jnp.where(done, X[1], X[0]), td_ms=td_ms, beta=beta, r_fast=r_fast, r_slow=r_slow, r_var=r_var,
                   has_r=has_r, ep=ep1, R=jnp.where(done, 0.0, R).astype(dt),
                   band=jnp.where(done, 0, band), env=jax.tree_util.tree_map(lambda x, y: jnp.where(done, x, y), env0,
                                                                              env),
                   key=key, frames=s["frames"] + 1, returns=returns, in_band=in_band, lengths=lengths, snaps=snaps,
                   betas=betas)
        finished = s["ep"] >= n_ep
        return jax.tree_util.tree_map(lambda old, nw: jnp.where(finished, old, nw), s, new)

    @functools.partial(jax.jit, static_argnums=(0, 2, 3, 4, 5))
    def chunk(self, S, n_ep, every, length, learn):
        """`length` frames of every run in the batch (vmap over runs, scan over frames)."""
        f = jax.vmap(lambda s: self.step(s, n_ep, every, learn))

        def body(S, _):
            return f(S), None
        S, _ = jax.lax.scan(body, S, None, length=length)
        return S


def run_batch(task, runs, hp, n_ep, every, eval_episodes=50, chunk=500, dtype=jnp.float32, log=print):
    """Train every run of `runs` [(p_cross, a_split, latents, seed)] (same shapes) for n_ep episodes, then the frozen
    test (eval_episodes on the final W and beta). Returns per-run dicts of numpy arrays and the NumPy agents."""
    built = [build(task, px, k, lat, seed, hp.lam, hp.route, hp.routing) for px, k, lat, seed in runs]
    spec = built[0][2]
    for _, _, sp in built[1:]:
        assert sp["N"] == spec["N"] and (sp["H"] == spec["H"]).all() and (sp["Hr"] == spec["Hr"]).all()
    B = Batch(task, spec, hp, dtype)
    keys = [jax.random.PRNGKey(seed * 1000 + i) for i, (*_, seed) in enumerate(runs)]
    S = [B.init_state(ag.W, ag.mask, k, n_ep, every) for (_, ag, _), k in zip(built, keys)]
    S = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *S)
    import time
    t0 = time.perf_counter()
    def tlog(m):
        log(f"  [{task}] {m}, {(time.perf_counter() - t0) / 60:.1f} min")
    train = _loop(B, S, n_ep, every, chunk, True, tlog)
    # frozen test: final W and beta, fresh episodes, no plasticity
    E = [B.init_state(train["W"][i], train["mask"][i], jax.random.PRNGKey(7_000_000 + seed * 1000 + i),
                      eval_episodes, eval_episodes, beta=train["beta"][i]) for i, (*_, seed) in enumerate(runs)]
    E = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *E)
    ev = _loop(B, E, eval_episodes, eval_episodes, chunk, False, lambda m: None)
    log(f"  [{task}] trained and tested {len(runs)} runs in {(time.perf_counter() - t0) / 60:.1f} min")
    return train, ev, built


def _loop(B, S, n_ep, every, chunk, learn, log):
    """Run chunks until every run has n_ep episodes. Finished runs are dropped from the stepped batch once at most half
    of it is still running (a run's runtime is that of the slowest run in its batch, so stragglers would otherwise pay
    for the whole batch); each new batch size compiles once. Returns the full batch as numpy arrays."""
    full = jax.tree_util.tree_map(lambda x: np.array(x), S)
    idx = np.arange(len(full["ep"]))
    cur = S
    while True:
        cur = B.chunk(cur, n_ep, every, chunk, learn)
        ep = np.asarray(cur["ep"])
        log(f"episodes {ep.min()}-{ep.max()} of {n_ep} over {len(idx)} stepped runs, "
            f"frames {int(np.asarray(cur['frames']).sum())}")
        active = ep < n_ep
        if not active.any() or active.sum() <= len(idx) // 2:
            def put(f, h, idx=idx):
                f[idx] = np.asarray(h)
                return f
            full = jax.tree_util.tree_map(put, full, cur)
            if not active.any():
                return full
            idx = idx[active]
            cur = jax.tree_util.tree_map(lambda x, idx=idx: jnp.asarray(x[idx]), full)
