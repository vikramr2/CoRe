"""The pushed stick (initialisation_prelim_test/stick_env.py) as pure JAX functions, for vmap over runs.

State: (theta, omega, t, sgn, wall) with sgn the side the stick lives on (-1 left / R episode, +1 right / L episode)
and wall 1.0 when the elastic wall at vertical is on (R and L tasks) and 0.0 for mix. The physics, stone, reward,
shaping and termination follow stick_env.StickWall step for step; the random draws come from JAX keys instead of the
environment's np_random, so trajectories match the NumPy environment in distribution, not draw for draw."""
import math

import jax
import jax.numpy as jnp

from initialisation_prelim_test.stick_env import (
    ARM,
    BAND,
    DT,
    FLAT,
    FORCES,
    I_STICK,
    KICK_HI,
    KICK_LO,
    L_STICK,
    M_STICK,
    OMEGA0,
    OMEGA_MAX,
    PUSH_COST,
    STONE_GAP,
    G,
)


def action_table(task):
    """(force (N), cost) per action index: R has Discrete(4) = none, push right w / m / s; L and mix Discrete(7) =
    none, left w / m / s, right w / m / s (stick_env.StickWall.decode)."""
    if task == "R":
        F = [0.0, *FORCES]
        C = [0.0, *PUSH_COST]
    else:
        F = [0.0, *(-f for f in FORCES), *FORCES]
        C = [0.0, *PUSH_COST, *PUSH_COST]
    return jnp.array(F), jnp.array(C)


def reset(key, task, start_deg):
    """New episode: side (mix: 50/50), |theta0| ~ U(start), omega0 ~ U(-OMEGA0, OMEGA0)."""
    k1, k2, k3 = jax.random.split(key, 3)
    if task == "R":
        sgn = -1.0
    elif task == "L":
        sgn = 1.0
    else:
        sgn = jnp.where(jax.random.uniform(k1) < 0.5, -1.0, 1.0)
    lo, hi = math.radians(start_deg[0]), math.radians(start_deg[1])
    theta = sgn * jax.random.uniform(k2, minval=lo, maxval=hi)
    omega = jax.random.uniform(k3, minval=-OMEGA0, maxval=OMEGA0)
    return dict(theta=theta, omega=omega, t=jnp.zeros((), jnp.int32), sgn=jnp.asarray(sgn, theta.dtype))


def step(key, s, action, task, F_tab, C_tab, max_steps, shaping_c=0.0, shaping_gamma=1.0):
    """One step: returns (state, reward, term, trunc, info) with info = in_band, stone, bounce."""
    wall = task != "mix"
    k1, k2, k3 = jax.random.split(key, 3)
    theta, omega = s["theta"], s["omega"]
    phi0 = 1.0 - jnp.abs(theta) / FLAT
    F = F_tab[action]
    acc = (M_STICK * G * L_STICK / 2 * jnp.sin(theta) + F * ARM) / I_STICK
    omega = omega + acc * DT
    stone = jax.random.uniform(k1) < DT / STONE_GAP
    side = jnp.where(theta != 0, jnp.sign(theta), jnp.where(jax.random.uniform(k2) < 0.5, 1.0, -1.0))
    omega = omega + jnp.where(stone, side * jax.random.uniform(k3, minval=KICK_LO, maxval=KICK_HI), 0.0)
    theta = theta + omega * DT
    if wall:
        bounce = s["sgn"] * theta < 0
        theta, omega = jnp.where(bounce, -theta, theta), jnp.where(bounce, -omega, omega)
    else:
        bounce = jnp.zeros((), bool)
    t = s["t"] + 1
    term = jnp.abs(theta) >= FLAT
    theta = jnp.where(term, jnp.sign(theta) * FLAT, theta)
    in_band = jnp.abs(theta) <= BAND
    r = in_band.astype(theta.dtype) - C_tab[action]
    if shaping_c:
        phi1 = jnp.where(term, 0.0, 1.0 - jnp.abs(theta) / FLAT)
        r = r + shaping_c * (shaping_gamma * phi1 - phi0)
    trunc = (~term) & (t >= max_steps)
    return dict(theta=theta, omega=omega, t=t, sgn=s["sgn"]), r, term, trunc, dict(in_band=in_band, stone=stone,
                                                                                    bounce=bounce)


def stimulus(theta, omega, ctrl_idx, N, n=12):
    """run.stick_stimulus: Gaussian RFs on an n x n (theta, omega) grid on the controller neurons ctrl_idx (sum 1)."""
    z = jnp.clip(jnp.stack([theta / FLAT, omega / OMEGA_MAX]), -1, 1)
    g = jnp.linspace(-1, 1, n)
    c = jnp.stack(jnp.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    d = (((c - z) / (2 / (n - 1))) ** 2).sum(1) / 2
    b = jnp.exp(-(d - d.min()))
    return jnp.zeros(N, theta.dtype).at[ctrl_idx].set(b / b.sum())
