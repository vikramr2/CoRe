"""The transfer test's environments (transfer_test/envs.py) as pure JAX functions, for vmap over runs.

One Env per condition (and 'cartpole', the source task: CartPole-v1 with CoRe's r_f = -1 on failure). An env state is
a dict {s: float vector, t: int32 step count}; Env.reset(key) -> state, Env.step(key, state, a) -> (state, r, term,
trunc, info) with info {success, fell, stone} (bool), Env.obs(state) -> the observation the Gymnasium environment
returns, Env.encode(obs) -> the two scaled variables of the controller grid (transfer_test.envs.ENCODERS).
Physics follow Gymnasium 1.x (CartPole-v1 Euler, Pendulum-v1, Acrobot-v1 'book' dynamics with one RK4 step of 0.2 s,
MountainCar-v0) and transfer_test.envs step for step; the random draws (resets, stones) come from JAX keys, so
trajectories match the NumPy environments in distribution, not draw for draw (check_transfer compares the dynamics
from equal states)."""
import dataclasses
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp

from initialisation_prelim_test import stick_env as se
from transfer_test import envs as E

PI = math.pi


@dataclasses.dataclass(frozen=True)
class Env:
    name: str
    reset: Callable
    step: Callable
    obs: Callable
    encode: Callable
    max_t: int


def _kick(key, theta, lo_hi):
    """envs.kick_away: U(lo, hi) away from upright (a random side when exactly upright)."""
    k1, k2 = jax.random.split(key)
    side = jnp.where(theta != 0, jnp.sign(theta), jnp.where(jax.random.uniform(k1) < 0.5, 1.0, -1.0))
    return side * jax.random.uniform(k2, minval=lo_hi[0], maxval=lo_hi[1])


def _done(s, t, term, max_t, r, info):
    return dict(s=s, t=t), r, term, (~term) & (t >= max_t), info


# ------------------------------------------------------------------ CartPole variants
def cartpole(physics="std", stones=False, reward="sparse"):
    length, masspole = (1.0, 0.2) if physics == "long" else (0.5, 0.1)
    masscart, g, force_mag, tau, x_thr = 1.0, 9.8, 10.0, 0.02, 2.4
    total = masspole + masscart
    pml = masspole * length

    def reset(key):
        return dict(s=jax.random.uniform(key, (4,), minval=-0.05, maxval=0.05), t=jnp.zeros((), jnp.int32))

    def step(key, st, a):
        x, x_dot, th, th_dot = st["s"]
        force = jnp.where(a == 1, force_mag, -force_mag)
        c, s = jnp.cos(th), jnp.sin(th)
        temp = (force + pml * th_dot ** 2 * s) / total
        thacc = (g * s - c * temp) / (length * (4.0 / 3.0 - masspole * c ** 2 / total))
        xacc = temp - pml * thacc * c / total
        x, x_dot, th, th_dot = x + tau * x_dot, x_dot + tau * xacc, th + tau * th_dot, th_dot + tau * thacc
        term = (x < -x_thr) | (x > x_thr) | (th < -E.CP_FAIL) | (th > E.CP_FAIL)
        k1, k2 = jax.random.split(key)
        stone = jnp.asarray(stones) & ~term & (jax.random.uniform(k1) < E.DT / E.CP_STONE_GAP)
        th_dot = th_dot + jnp.where(stone, _kick(k2, th, E.CP_KICK), 0.0)
        r = jnp.where(term, -1.0, 0.0)
        if reward == "dense":  # survival form: 1 - |theta| / fail per step, -1 on failure
            r = jnp.where(term, -1.0, 1.0 - jnp.minimum(jnp.abs(th), E.CP_FAIL) / E.CP_FAIL)
        info = dict(success=jnp.zeros((), bool), fell=term, stone=stone)
        return _done(jnp.stack([x, x_dot, th, th_dot]), st["t"] + 1, term, E.MAX_STEPS, r, info)

    return reset, step, lambda st: st["s"], lambda o: jnp.stack([o[2] / 0.21, o[3] / 3.5])


# ------------------------------------------------------------------ pushed stick, two actions
def stick(reward="dense", kick=E.STICK_KICK):
    def reset(key):
        k1, k2 = jax.random.split(key)
        return dict(s=jnp.stack([jax.random.uniform(k1, minval=-E.STICK_START, maxval=E.STICK_START),
                                 jax.random.uniform(k2, minval=-E.STICK_OMEGA0, maxval=E.STICK_OMEGA0)]),
                    t=jnp.zeros((), jnp.int32))

    def step(key, st, a):
        th, om = st["s"]
        F = jnp.where(a == 1, E.STICK_FORCE, -E.STICK_FORCE)
        om = om + (se.M_STICK * se.G * se.L_STICK / 2 * jnp.sin(th) + F * se.ARM) / se.I_STICK * E.DT
        k1, k2 = jax.random.split(key)
        stone = jax.random.uniform(k1) < E.DT / se.STONE_GAP
        om = om + jnp.where(stone, _kick(k2, th, kick), 0.0)
        th = th + om * E.DT
        term = jnp.abs(th) >= E.STICK_FAIL
        r = jnp.where(term, -1.0, 0.0)
        if reward == "dense":
            r = jnp.where(term, -1.0, 1.0 - jnp.minimum(jnp.abs(th), E.STICK_FAIL) / E.STICK_FAIL)
        info = dict(success=jnp.zeros((), bool), fell=term, stone=stone)
        return _done(jnp.stack([th, om]), st["t"] + 1, term, E.MAX_STEPS, r, info)

    return reset, step, lambda st: st["s"], lambda o: jnp.stack([o[0] / E.STICK_FAIL, o[1] / 3.0])


# ------------------------------------------------------------------ Pendulum-v1, torque +-2
def pendulum():
    g, m, length, dt, max_speed = 10.0, 1.0, 1.0, 0.05, 8.0

    def reset(key):
        k1, k2 = jax.random.split(key)
        return dict(s=jnp.stack([jax.random.uniform(k1, minval=-PI, maxval=PI),
                                 jax.random.uniform(k2, minval=-1.0, maxval=1.0)]), t=jnp.zeros((), jnp.int32))

    def step(key, st, a):
        th, thdot = st["s"]
        u = jnp.where(a == 1, 2.0, -2.0)
        norm = ((th + PI) % (2 * PI)) - PI
        cost = norm ** 2 + 0.1 * thdot ** 2 + 0.001 * u ** 2
        thdot = jnp.clip(thdot + (3 * g / (2 * length) * jnp.sin(th) + 3.0 / (m * length ** 2) * u) * dt,
                         -max_speed, max_speed)
        th = th + thdot * dt
        z = jnp.zeros((), bool)
        return _done(jnp.stack([th, thdot]), st["t"] + 1, z, 200, -cost / E.PEND_MAX,
                     dict(success=z, fell=z, stone=z))

    def obs(st):
        th, thdot = st["s"]
        return jnp.stack([jnp.cos(th), jnp.sin(th), thdot])

    return reset, step, obs, lambda o: jnp.stack([jnp.arctan2(o[1], o[0]) / PI, o[2] / 8.0])


# ------------------------------------------------------------------ Acrobot-v1, torque +-1
def acrobot():
    m1 = m2 = l1 = 1.0
    lc1 = lc2 = 0.5
    I1 = I2 = 1.0
    g, dt, v1, v2 = 9.8, 0.2, 4 * PI, 9 * PI

    def dsdt(y, a):
        t1, t2, d1_, d2_ = y
        d1 = m1 * lc1 ** 2 + m2 * (l1 ** 2 + lc2 ** 2 + 2 * l1 * lc2 * jnp.cos(t2)) + I1 + I2
        d2 = m2 * (lc2 ** 2 + l1 * lc2 * jnp.cos(t2)) + I2
        phi2 = m2 * lc2 * g * jnp.cos(t1 + t2 - PI / 2.0)
        phi1 = (-m2 * l1 * lc2 * d2_ ** 2 * jnp.sin(t2) - 2 * m2 * l1 * lc2 * d2_ * d1_ * jnp.sin(t2)
                + (m1 * lc1 + m2 * l1) * g * jnp.cos(t1 - PI / 2) + phi2)
        dd2 = (a + d2 / d1 * phi1 - m2 * l1 * lc2 * d1_ ** 2 * jnp.sin(t2) - phi2) / (m2 * lc2 ** 2 + I2 - d2 ** 2 / d1)
        dd1 = -(d2 * dd2 + phi1) / d1
        return jnp.stack([d1_, d2_, dd1, dd2])

    def wrap(x):
        return jnp.where(x > PI, x - 2 * PI, jnp.where(x < -PI, x + 2 * PI, x))

    def reset(key):
        return dict(s=jax.random.uniform(key, (4,), minval=-0.1, maxval=0.1), t=jnp.zeros((), jnp.int32))

    def step(key, st, a):
        y, tq = st["s"], jnp.where(a == 1, 1.0, -1.0)
        k1 = dsdt(y, tq)
        k2 = dsdt(y + dt / 2 * k1, tq)
        k3 = dsdt(y + dt / 2 * k2, tq)
        k4 = dsdt(y + dt * k3, tq)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        y = jnp.stack([wrap(y[0]), wrap(y[1]), jnp.clip(y[2], -v1, v1), jnp.clip(y[3], -v2, v2)])
        term = -jnp.cos(y[0]) - jnp.cos(y[1] + y[0]) > 1.0
        h = (-jnp.cos(y[0]) - jnp.cos(y[0] + y[1])) / 2
        z = jnp.zeros((), bool)
        return _done(y, st["t"] + 1, term, 500, (h - 1) / 2, dict(success=term, fell=z, stone=z))

    def obs(st):
        t1, t2, d1, d2 = st["s"]
        return jnp.stack([jnp.cos(t1), jnp.sin(t1), jnp.cos(t2), jnp.sin(t2), d1, d2])

    return reset, step, obs, lambda o: jnp.stack([jnp.arctan2(o[1], o[0]) / PI, jnp.arctan2(o[3], o[2]) / PI])


# ------------------------------------------------------------------ MountainCar-v0, push left / right
def mountaincar():
    def phi(x, v):
        return (0.0025 * jnp.sin(3 * x) / 3 + v * v / 2 - E.MC_E0) / (E.MC_E1 - E.MC_E0)

    def reset(key):
        return dict(s=jnp.stack([jax.random.uniform(key, minval=-0.6, maxval=-0.4), jnp.zeros(())]),
                    t=jnp.zeros((), jnp.int32))

    def step(key, st, a):
        x, v = st["s"]
        phi0 = phi(x, v)
        v = jnp.clip(v + jnp.where(a == 1, 1.0, -1.0) * 0.001 + jnp.cos(3 * x) * (-0.0025), -0.07, 0.07)
        x = jnp.clip(x + v, -1.2, 0.6)
        v = jnp.where((x == -1.2) & (v < 0), 0.0, v)
        term = (x >= E.MC_GOAL) & (v >= 0)
        r = jnp.where(term, 1.0, phi(x, v)) - phi0
        z = jnp.zeros((), bool)
        return _done(jnp.stack([x, v]), st["t"] + 1, term, E.MC_STEPS, r, dict(success=term, fell=z, stone=z))

    return reset, step, lambda st: st["s"], lambda o: jnp.stack([(o[0] + 0.3) / 0.9, o[1] / 0.07])


MAKERS = {
    "cartpole": lambda: cartpole("std", False, "sparse"),
    "cp_long_dense": lambda: cartpole("long", False, "dense"),
    "cp_long_sparse": lambda: cartpole("long", False, "sparse"),
    "cp_stones_dense": lambda: cartpole("std", True, "dense"),
    "cp_stones_sparse": lambda: cartpole("std", True, "sparse"),
    "stick_dense": lambda: stick("dense"),
    "stick_sparse": lambda: stick("sparse"),
    "pendulum_dense": pendulum,
    "acrobot_dense": acrobot,
    "mountaincar_dense": mountaincar,
}
MAX_T = {"pendulum_dense": 200, "mountaincar_dense": E.MC_STEPS}


def make(cond):
    reset, step, obs, encode = MAKERS[cond]()
    return Env(cond, reset, step, obs, encode, MAX_T.get(cond, E.MAX_STEPS))


def grid_stimulus(z, ctrl, N, n=6, sigma=0.4):
    """transfer_test.envs.grid_stimulus (= core.cartpole_stimulus on scaled variables): v over N neurons."""
    x = jnp.clip(z, -1, 1)
    g = jnp.linspace(-1, 1, n)
    c = jnp.stack(jnp.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    b = jnp.exp(-((c - x) ** 2).sum(1) / (2 * sigma ** 2))
    return jnp.zeros(N, b.dtype).at[ctrl].set(b / b.sum())
