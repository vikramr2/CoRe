"""Per-frame equivalence of the JAX agent with the NumPy agent (float64): from the same network state, the walk and
critic features, the pre-TD updates (eligibility, map term, homeostasis) and the critic + task update must agree to
rounding. Run from the repo root: python -m jax_stdp.check"""
import jax

jax.config.update("jax_platforms", "cpu")  # float64 check: CPU only (Metal has no float64)
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from initialisation_prelim_test.run import stick_stimulus  # noqa: E402
from mapstdp import core as npcore  # noqa: E402

from . import core  # noqa: E402
from .agent import Batch, Hyper, build  # noqa: E402


def main(tol=1e-10):
    ok = True
    for task, k, lat in (("R", 1, 2), ("mix", 3, 0), ("L", 3, 2)):
        cfg, ag, spec = build(task, 0.25, k, lat, seed=3)
        B = Batch(task, spec, Hyper(), jnp.float64)
        rng = np.random.default_rng(0)
        ag.W = npcore.clip_weights(ag.W * rng.uniform(0.5, 1.5, ag.W.shape), ag.mask)  # a non-trivial state
        ag.beta, ag.u = 2.5, rng.normal(size=ag.u.shape)
        e0 = rng.normal(size=ag.W.shape) * 1e-3 * ag.mask
        for trial in range(3):
            o = (rng.uniform(-1.2, 1.2), rng.uniform(-3, 3))
            v = stick_stimulus(o, ag.m, ag.roles)
            pi_np = npcore.flow(ag.W, v, 0.2, 20)
            x_np = ag.feats(pi_np, o)
            Pi, _, X = B.frames(jnp.asarray(ag.W), jnp.array([o[0]]), jnp.array([o[1]]), jnp.float64(ag.beta),
                                jax.random.split(jax.random.PRNGKey(0), 1))
            d1, d2 = np.abs(np.asarray(Pi[0]) - pi_np).max(), np.abs(np.asarray(X[0]) - x_np).max()
            # pre-TD updates on the NumPy agent
            a = int(rng.integers(spec["n_act"]))
            kappa = ag.W / ag.W.sum(0) * pi_np
            W0 = ag.W.copy()
            e_np = ag.pre_td_v4(pi_np, kappa, a, e0.copy())
            W_np = ag.W.copy()
            ag.W = W0
            Wj, ej = jnp.asarray(W0), jnp.asarray(e0)
            kj = core.transition(Wj) * jnp.asarray(pi_np)
            p, q, _ = core.module_stats(Wj, jnp.asarray(pi_np), B.H)
            ej = core.eligibility_step(ej, Wj, kj, jnp.asarray(pi_np), B.Hr, B.isA, B.a0 + a, jnp.float64(ag.beta))
            Wj = core.structural_update(Wj, jnp.asarray(ag.mask), core.modulator(p, q, B.route), kj, B.H, cfg.lam)
            Wj = core.homeostasis_update(Wj, jnp.asarray(ag.mask), kj)
            d3, d4 = np.abs(np.asarray(ej) - e_np).max(), np.abs(np.asarray(Wj) - W_np).max()
            # critic + task step
            x2 = x_np[::-1].copy()
            r, term = 0.7, False
            u0, td0 = ag.u.copy(), ag.td_ms
            ag.W = W_np
            delta_np = ag.critic_step(x_np, x2, term, r)
            ag.task_step(e_np, delta_np)
            u = jnp.asarray(u0)
            delta = 0.1 * r + 0.99 * u @ x2 - u @ x_np
            u = u + core.ETA_V * delta * x_np / (x_np @ x_np)
            td = td0 + (delta ** 2 - td0) / core.TD_TAU
            Wt = core.clip_weights(jnp.asarray(W_np) + 5.0 / (1 + ag.ep / 300) * delta * 0.04 / jnp.sqrt(td) * e_np,
                                   jnp.asarray(ag.mask))
            d5, d6 = abs(float(delta) - delta_np), np.abs(np.asarray(Wt) - ag.W).max()
            d7 = np.abs(np.asarray(u) - ag.u).max()
            worst = max(d1, d2, d3, d4, d5, d6, d7)
            ok &= worst < tol
            print(f"{task} a{k} lat{lat} trial {trial}: max |diff| walk {d1:.1e} x {d2:.1e} e {d3:.1e} "
                  f"W(pre-TD) {d4:.1e} delta {d5:.1e} W(task) {d6:.1e} u {d7:.1e}")
    print("jax_stdp check:", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
