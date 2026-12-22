"""Equivalence of the JAX transfer test with the NumPy one (float64). Run from the repo root:
  python -m jax_stdp.check_transfer
1. Environments: for every condition, the JAX step from the NumPy environment's own state (synchronised every step,
   random actions, stones off: the stone draws differ by construction) gives the same next state, reward and
   termination.
2. Agent: for every condition and the arms T, Toff, sealed (and S on one condition), one full Batch.step from a
   perturbed network state against the NumPy agent (transfer_test.run.SealedAgent for sealed): pre-TD updates, the
   environment's transition, next frame, critic and task term; W, the trace, the critic weights and the TD normaliser
   must agree to rounding."""
import jax

jax.config.update("jax_platforms", "cpu")  # float64 check: CPU only (Metal has no float64)
jax.config.update("jax_enable_x64", True)
import gymnasium as gym  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from mapstdp import core as npcore  # noqa: E402
from transfer_test import envs as E  # noqa: E402

from . import transfer_envs as TE  # noqa: E402
from .transfer import Batch, Hyper, build  # noqa: E402


def np_env(cond):
    """The NumPy environment with stones off (StickPush: kick 0, the draw is still made)."""
    if cond == "cartpole":
        return gym.make("CartPole-v1")
    ep, kw = E.CONDS[cond]
    if ep is E.CartPoleVar:
        return ep(**(kw | {"stones": False}))
    if ep is E.StickPush:
        return ep(**(kw | {"kick": (0.0, 0.0)}))
    return ep(**kw)


def jax_env(cond):
    if cond.startswith("cp_"):
        _, physics, reward = cond.split("_")
        return TE.cartpole("long" if physics == "long" else "std", False, reward)[:2]
    if cond.startswith("stick"):
        return TE.stick(cond.split("_")[1], kick=(0.0, 0.0))[:2]
    return TE.MAKERS[cond]()[:2]


def np_state(env):
    u = env.unwrapped
    return np.array([u.theta, u.omega]) if isinstance(u, E.StickPush) else np.array(u.state, float)


def set_np_state(env, s):
    u = env.unwrapped
    if isinstance(u, E.StickPush):
        u.theta, u.omega = float(s[0]), float(s[1])
    else:
        u.state = np.array(s, float) if not isinstance(u.state, tuple) else (float(s[0]), float(s[1]))


def check_env(cond, steps=300, tol=1e-6):
    env, (_, step) = np_env(cond), jax_env(cond)
    rng = np.random.default_rng(1)
    worst, n = 0.0, 0
    for ep in range(3):
        env.reset(seed=ep)
        if cond == "mountaincar_dense":
            env.unwrapped.state = (float(rng.uniform(-1.0, 0.3)), float(rng.uniform(-0.05, 0.05)))
            env.phi0 = env.phi(np.array(env.unwrapped.state))
        for t in range(steps):
            s0 = np_state(env)
            a = int(rng.integers(2))
            _, r, term, trunc, _ = env.step(a)
            if cond == "cartpole":  # CoRe's r_f of CartPole-v1 (tasks.TASKS['CartPole'].reward)
                r = -1.0 if term else 0.0
            st, rj, tj, _, _ = step(jax.random.PRNGKey(t), dict(s=jnp.asarray(s0), t=jnp.int32(0)), a)
            d = max(np.abs(np.asarray(st["s"]) - np_state(env)).max(), abs(float(rj) - r))
            worst, n = max(worst, d), n + 1
            if bool(tj) != bool(term):
                print(f"  {cond}: termination differs at step {t}")
                return False
            if term or trunc:
                break
    print(f"  env {cond:18s} {n} steps, max |diff| {worst:.1e}")
    return worst < tol


def check_step(cond, arm, tol=1e-9):
    """One Batch.step against the NumPy agent from the same perturbed state."""
    from transfer_test.run import task_name  # noqa: F401  (registers the tasks)
    cfg, ag, spec = build(cond, arm, seed=2)
    rng = np.random.default_rng(3)
    W = npcore.clip_weights(ag.W * rng.uniform(0.5, 1.5, ag.W.shape), ag.mask)
    ag.W = W.copy()
    free = np.ones_like(ag.mask)
    if arm == "sealed":
        ag.seal()
        free = ag.plastic | ~ag.mask
    B = Batch(cond, spec, Hyper(), jnp.float64)
    st = B.init_state(W, ag.mask, free, cfg.lam, jax.random.PRNGKey(5), 10, 5, 2.5)
    st["u"] = jnp.asarray(rng.normal(size=st["u"].shape))
    st["e"] = jnp.asarray(rng.normal(size=W.shape) * 1e-3 * ag.mask)
    new = B.step(st, 10, 5, True)
    # NumPy: the same frame
    ag.beta, ag.u, ag.ep = 2.5, np.asarray(st["u"]).copy(), 0
    o = np.asarray(B.env.obs(st["env"]))
    v = ag.stim(o)
    pi = npcore.flow(ag.W, v, 0.2, 20)
    d_walk = np.abs(pi - np.asarray(st["pi"])).max()
    a = int(st["a"])
    e = ag.pre_td_updates(pi, ag.W / ag.W.sum(0) * pi, a, np.asarray(st["e"]).copy())
    env_next = B.env.step(jax.random.split(st["key"], 5)[1], st["env"], st["a"])
    st2, r, term, trunc, _ = env_next
    assert not (bool(term) or bool(trunc)), "pick a state that does not end the episode"
    o2 = np.asarray(B.env.obs(st2))
    pi2 = npcore.flow(ag.W, ag.stim(o2), 0.2, 20)
    x, x2 = ag.feats(pi, o), ag.feats(pi2, o2)
    delta = ag.critic_step(x, x2, bool(term), float(r))
    ag.task_step(e, delta)
    diffs = dict(walk=d_walk, W=np.abs(np.asarray(new["W"]) - ag.W).max(), e=np.abs(np.asarray(new["e"]) - e).max(),
                 u=np.abs(np.asarray(new["u"]) - ag.u).max(), td_ms=abs(float(new["td_ms"]) - ag.td_ms),
                 pi_next=np.abs(np.asarray(new["pi"]) - pi2).max())
    if arm == "sealed":
        diffs["frozen moved"] = float(np.abs(np.asarray(new["W"]) - W)[~ag.plastic].max())
    worst = max(diffs.values())
    print(f"  step {cond:18s} {arm:6s} " + " ".join(f"{k} {x:.1e}" for k, x in diffs.items()))
    return worst < tol


def main():
    ok = True
    print("environments (JAX step from the NumPy state):")
    for cond in ("cartpole", *E.CONDS):
        ok &= check_env(cond)
    print("agent (one Batch.step vs the NumPy agent, float64):")
    for cond in ("cartpole", *E.CONDS):
        for arm in ("T", "Toff", "sealed") if cond != "cartpole" else ("S",):
            ok &= check_step(cond, arm)
    print("jax_stdp transfer check:", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
