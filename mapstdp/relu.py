"""ReLU (threshold-linear) rate engine for Map-STDP (Proposal): the flow engine with a threshold-linear neuron.

Neuron: a threshold-linear rate unit. With T = W / d (column-normalised, as the walk of every engine), the network is
the threshold-linear network (TLN)
    tau dr/dt = -r + [ g T r + alpha v - theta_abs ]_+ ,      g = 1 - alpha (default), theta_abs = theta * alpha / N,
with v(o) the stimulus (teleportation, sums to 1 over the controller) and N the number of neurons. theta is in units of
the mean teleportation per neuron (alpha / N), so theta = 0 is the linear flow engine exactly: every input is >= 0 there
(W >= 0, v >= 0) and the ReLU never cuts. theta > 0 silences every neuron whose drive stays below the threshold.
Steady state: the fixed point r* = F(r*), F(r) = [g T r + b]_+, b = alpha v - theta_abs. F is a contraction in the L1
norm with factor g < 1 (T is column-stochastic, so ||T||_1 = 1, and the ReLU is 1-Lipschitz), so r* is unique and the
iteration r <- F(r) converges geometrically from any start (rates(); n hops instead truncates it like core.flow's
N_HOPS; n hops with theta = 0 from r0 = v is core.flow bit for bit). The continuous TLN converges to the same
r* (tln_ode).
Walk: the normalised rates pi = (r* + EPS) / sum(r* + EPS) (EPS keeps silent neurons and modules at a negligible
positive share, so the policy and the module tables never divide by zero), with the expected pairings J = T * pi as in
the flow engine: a silent sender (r_j = 0) passes no flow; flow into a silent neuron still counts as a transition.
Self-check: python -m mapstdp.relu"""
import dataclasses

import numpy as np

EPS = 1e-12


@dataclasses.dataclass(frozen=True)
class ReLUParams:
    theta: float = 1.0  # threshold in units of alpha / N (0 = the linear flow engine)
    gain: float | None = None  # recurrent gain g (None: 1 - alpha, the walk's continuation probability)
    n: int | None = None  # None: iterate to the fixed point (tol); an int: exactly n hops (core.flow's truncation)
    tol: float = 1e-10  # L1 change per iteration, relative to sum(r), that ends the fixed-point iteration
    max_iter: int = 1000


def drive(v, alpha, p, N):
    """b = alpha v - theta alpha / N."""
    return alpha * v - p.theta * alpha / N


def rates(W, v, p, alpha=0.2, r0=None):
    """Steady-state rates r* of the TLN (module doc) and info dict(it, converged, active, r): iterations used, whether
    the tolerance was met (always True with p.n), the fraction of neurons with r > 0. r0: warm start (default v, so
    that theta = 0 with p.n hops reproduces core.flow)."""
    T = W / W.sum(0)
    g = 1 - alpha if p.gain is None else p.gain
    b = drive(v, alpha, p, len(v))
    r = v.copy() if r0 is None else np.asarray(r0, float).copy()
    it, ok = 0, p.n is not None
    while it < (p.n if p.n is not None else p.max_iter):
        r2 = np.maximum(g * T @ r + b, 0.0)
        ch, r, it = np.abs(r2 - r).sum(), r2, it + 1
        if p.n is None and ch <= p.tol * max(r.sum(), 1e-300):
            ok = True
            break
    return r, dict(it=it, converged=ok, active=float((r > 0).mean()), r=r)


def walk(W, v, p, alpha=0.2, r0=None):
    """The walk's pi = normalised rates (module doc) and the rates() info."""
    r, info = rates(W, v, p, alpha, r0)
    x = r + EPS
    return x / x.sum(), info


def tln_ode(W, v, p, alpha=0.2, dt=0.1, steps=4000):
    """Euler integration (step dt in units of tau) of tau dr/dt = -r + [g T r + b]_+ from r = 0: the continuous TLN,
    whose fixed point is rates()' r*."""
    T = W / W.sum(0)
    g = 1 - alpha if p.gain is None else p.gain
    b = drive(v, alpha, p, len(v))
    r = np.zeros(len(v))
    for _ in range(steps):
        r += dt * (-r + np.maximum(g * T @ r + b, 0.0))
    return r


def _check():
    from mapstdp import core
    W, m, roles, _ = core.build_network((36, 16, 16, 16, 16), "CLLAA", p_cc=0.0, seed=3)
    rng = np.random.default_rng(0)
    ok = True
    for trial in range(5):
        v = core.cartpole_stimulus(rng.uniform(-0.2, 0.2, 4) * [1, 1, 1, 10], m, roles)
        # 1. theta = 0: the linear flow engine, bit for bit with n hops from v, and the exact solve when converged
        r20, _ = rates(W, v, ReLUParams(theta=0.0, n=20))
        ok &= bool(np.array_equal(r20, core.flow(W, v, 0.2, 20)))
        rc, info = rates(W, v, ReLUParams(theta=0.0))
        ok &= bool(info["converged"]) and np.allclose(rc, core.flow(W, v, 0.2), atol=1e-12, rtol=1e-8)
        # 2. theta > 0: a fixed point of F, reached by the ODE too, sparser as theta grows, no negative rates
        act = []
        for th in (0.5, 1.0, 2.0, 4.0):
            p = ReLUParams(theta=th)
            r, info = rates(W, v, p)
            T = W / W.sum(0)
            res = np.abs(r - np.maximum(0.8 * T @ r + drive(v, 0.2, p, len(v)), 0)).sum()
            ok &= bool(info["converged"]) and res < 1e-8 and (r >= 0).all()
            ok &= bool(np.allclose(tln_ode(W, v, p), r, atol=1e-9))
            act.append(info["active"])
            pi, _ = walk(W, v, p)
            ok &= bool(abs(pi.sum() - 1) < 1e-12 and (pi > 0).all())
        ok &= all(a >= b for a, b in zip(act, act[1:]))
        if trial == 0:
            print("active fraction at theta 0.5 / 1 / 2 / 4:", " / ".join(f"{a:.2f}" for a in act))
    # 3. contraction: two starts converge to the same r*
    p = ReLUParams(theta=1.0)
    r1, _ = rates(W, v, p, r0=np.zeros(len(v)))
    r2, _ = rates(W, v, p, r0=rng.random(len(v)))
    ok &= bool(np.allclose(r1, r2, atol=1e-10))
    print("relu self-check:", "OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if _check() else 1)
