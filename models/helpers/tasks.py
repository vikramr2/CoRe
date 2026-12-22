"""The task registry shared by both models (docs/SPEC.md §4, docs/model.md §1): per Gymnasium task the module
sizes, the stimulus encoder v(o) over the controller and the reward r_f fed to the TD error (Eq. 4c); the
iteration 012 encoders (grid, Fourier) and the separate critic layer. Details in models/basic.py's docstring."""
import dataclasses
import re
from collections.abc import Callable

import gymnasium as gym
import numpy as np

from mapstdp import core

LATENTS, ACTION_SIZE, ENC_SEED, POOL = (16, 16), 16, 777, 20000


@dataclasses.dataclass
class Task:
    env_id: str
    n_actions: int
    n_ctrl: int
    episodes: int  # default training length (M3 reporting unit: 5 seeds x episodes)
    reward: Callable  # (r, term) -> r_f of Eq. 4c
    encoder: str  # 'cartpole' | 'grid' | 'pool' | 'fourier' (with_encoder) | 'xgrid' (iteration 019)
    enc: dict = dataclasses.field(default_factory=dict)  # fitted encoder state (centers, sigma, normalisation)
    a_split: bool = False  # iteration 019: ONE action community of n_actions x ACTION_SIZE neurons, read out in halves

    @property
    def sizes(self):
        if self.a_split:
            return (self.n_ctrl, *LATENTS, ACTION_SIZE * self.n_actions)
        return (self.n_ctrl, *LATENTS, *(ACTION_SIZE,) * self.n_actions)

    @property
    def roles(self):
        return "C" + "L" * len(LATENTS) + "A" * (1 if self.a_split else self.n_actions)

    def stim(self, o, m, roles):
        """v(o) over the controller neurons."""
        if self.encoder == "cartpole":
            return core.cartpole_stimulus(o, m, roles)
        if self.encoder == "xgrid":
            return xgrid_stimulus(o, m, roles)
        if self.encoder == "fourier":
            e = self.enc
            return core.fourier_stimulus(unit(o, e["lo"], e["hi"]), e["C"], m, roles, e["onoff"], e["bias"])
        if not self.enc:
            self.enc = fit_encoder(self)
        e = self.enc
        return core.rbf_stimulus(np.clip((np.asarray(o, float) - e["shift"]) / e["scale"], *e["clip"]),
                                 e["centers"], e["sigma"], m, roles)


def random_states(env_id, n_actions, n, seed):
    """n states visited by a uniform-random policy, episodes from consecutive resets."""
    env, rng, obs = gym.make(env_id), np.random.default_rng(seed), []
    while len(obs) < n:
        o, _ = env.reset(seed=int(rng.integers(1 << 30)))
        done = False
        while not done:
            obs.append(o)
            o, _, term, trunc, _ = env.step(int(rng.integers(n_actions)))
            done = term or trunc
    return np.array(obs[:n])


def fit_encoder(task):
    """Encoder state for the 'grid' and 'pool' encoders (fixed seed: a sensory front-end shared by every agent seed)."""
    if task.encoder == "grid":
        sp = gym.make(task.env_id).observation_space
        g = np.linspace(-1, 1, 6)
        return dict(shift=(sp.high + sp.low) / 2, scale=(sp.high - sp.low) / 2, clip=(-1, 1), sigma=0.4,
                    centers=np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2))
    X = random_states(task.env_id, task.n_actions, POOL, ENC_SEED)
    shift, scale = X.mean(0), np.maximum(X.std(0), 1e-6)
    Z = (X - shift) / scale
    C = Z[np.random.default_rng(ENC_SEED).choice(len(Z), task.n_ctrl, replace=False)]
    D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1)) + np.diag(np.full(len(C), np.inf))
    return dict(shift=shift, scale=scale, clip=(-4, 4), centers=C, sigma=float(np.median(D.min(1))))


TASKS = {t.env_id.split("-")[0]: t for t in (
    Task("CartPole-v1", 2, 36, 1500, lambda r, term: -1.0 if term else 0.0, "cartpole"),
    Task("MountainCar-v0", 3, 36, 1500, lambda r, term: 0.1 * r, "grid"),
    Task("Acrobot-v1", 3, 64, 1000, lambda r, term: 0.1 * r, "pool"),
    Task("LunarLander-v3", 4, 64, 1000, lambda r, term: 0.01 * r, "pool"),
)}
# CartPole with the 'pool' encoder over all four observations (iteration 006): the M2 encoder sees only theta and
# theta_dot, so neither the policy nor a network-activity critic can see the cart position that ends sharp-policy runs.
TASKS["CartPoleFull"] = Task("CartPole-v1", 2, 64, 1500, TASKS["CartPole"].reward, "pool")


# Iteration 012 (Proposal): encoder and critic-layer specs.
#   g<n>[s<sigma>]          n x n Gaussian grid over a 2-D observation normalised by its bounds to [-1, 1]
#                           (sigma default 0.8 x the grid spacing 2 / (n - 1)); MountainCar only.
#   f<order>c<conj>[h][b]   Fourier basis over the observation scaled to [0, 1] by FOURIER_BOUNDS: coefficient vectors
#                           in {0..order}^d with 1..conj nonzero entries, ON/OFF split ([cos]+, [-cos]+) or, with h,
#                           (1 + cos) / 2; b appends a constant unit. One feature per controller neuron.
FOURIER_BOUNDS = {  # (lo, hi) per observation dimension, clipped outside (hand-set from the observation physics)
    "CartPole-v1": ([-2.4, -2.0, -0.21, -2.5], [2.4, 2.0, 0.21, 2.5]),
    "Acrobot-v1": ([-1, -1, -1, -1, -2 * np.pi, -4 * np.pi], [1, 1, 1, 1, 2 * np.pi, 4 * np.pi]),
    "LunarLander-v3": ([-1, -0.1, -1.5, -2.0, -1.5, -2.0, 0, 0], [1, 1.5, 1.5, 0.5, 1.5, 2.0, 1, 1]),
}


def unit(o, lo, hi):
    """Observation scaled to [0, 1] by (lo, hi), clipped."""
    return np.clip((np.asarray(o, float) - lo) / (hi - lo), 0, 1)


def grid_centers(n):
    g = np.linspace(-1, 1, n)
    return np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)


def parse_spec(spec):
    """'g12s0.15' -> ('grid', 12, 0.15); 'f2c2' -> ('fourier', 2, 2, onoff, bias)."""
    g = re.fullmatch(r"g(\d+)(?:s([\d.]+))?", spec)
    if g:
        n = int(g[1])
        return "grid", n, float(g[2]) if g[2] else 0.8 * 2 / (n - 1)
    f = re.fullmatch(r"f(\d+)c(\d+)(h?)(b?)", spec)
    assert f, f"bad encoder spec {spec!r}"
    return "fourier", int(f[1]), int(f[2]), not f[3], bool(f[4])


def with_encoder(task, spec):
    """The task with the controller encoder spec (n_ctrl = feature count, enc prebuilt)."""
    kind, *a = parse_spec(spec)
    if kind == "grid":
        sp = gym.make(task.env_id).observation_space
        assert sp.shape == (2,), "grid encoder specs are for 2-D observations"
        enc = dict(shift=(sp.high + sp.low) / 2, scale=(sp.high - sp.low) / 2, clip=(-1, 1), sigma=a[1],
                   centers=grid_centers(a[0]))
        return dataclasses.replace(task, n_ctrl=a[0] ** 2, encoder="grid", enc=enc)
    lo, hi = (np.array(x, float) for x in FOURIER_BOUNDS[task.env_id])
    C = core.fourier_coeffs(len(lo), a[0], a[1])
    enc = dict(lo=lo, hi=hi, C=C, onoff=a[2], bias=a[3])
    return dataclasses.replace(task, n_ctrl=len(C) * (2 if a[2] else 1) + a[3], encoder="fourier", enc=enc)


def critic_layer(task, spec):
    """Separate critic (iteration 012 B, Proposal): a fixed nonnegative RF layer y = phi(o) outside the actor.
    Grid specs: Gaussian RFs normalised to sum 1 (as the controller's v); Fourier specs: raw rates (no normalisation),
    so V = u . y is a linear function of the Fourier features (with b: plus a constant)."""
    kind, *a = parse_spec(spec)
    if kind == "grid":
        sp = gym.make(task.env_id).observation_space
        shift, scale, C, s = (sp.high + sp.low) / 2, (sp.high - sp.low) / 2, grid_centers(a[0]), a[1]

        def phi(o):
            d2 = ((C - np.clip((np.asarray(o, float) - shift) / scale, -1, 1)) ** 2).sum(1)
            b = np.exp(-(d2 - d2.min()) / (2 * s ** 2))
            return b / b.sum()
        return phi
    lo, hi = (np.array(x, float) for x in FOURIER_BOUNDS[task.env_id])
    C = core.fourier_coeffs(len(lo), a[0], a[1])
    return lambda o: core.fourier_features(unit(o, lo, hi), C, a[2], a[3])


# Iteration 019 (Proposal): the wall-transfer experiment (experiments/wall_transfer.py). Kept out of TASKS so the
# registry-wide loops (basic --summary, --fidelity) and every existing run are untouched; Agent looks tasks up in
# ALL_TASKS.
XGRID_N, XGRID_NX, XGRID_SCALE = 6, 4, (2.4, 0.21, 3.5)  # th / thd grid, x bands, scales of (x, th, thd)


def xgrid_stimulus(o, m, roles, n=XGRID_N, nx=XGRID_NX, scale=XGRID_SCALE):
    """Conjunctive Gaussian RFs on an nx x n x n grid over (x / 2.4, theta / 0.21, theta_dot / 3.5) clipped to [-1, 1],
    sigma = the grid spacing per dimension (theta, theta_dot: 0.4 as cartpole_stimulus; x: 2 / (nx - 1)). Controller
    neuron order is x-major: the first nx // 2 bands (n^2 neurons each) lie at x < 0, the rest at x > 0. v sums to 1;
    the exponent is shifted by its minimum (finite far from every center)."""
    o = np.asarray(o, float)
    z = np.clip(np.array([o[0], o[2], o[3]]) / scale, -1, 1)
    gx, g = np.linspace(-1, 1, nx), np.linspace(-1, 1, n)
    c = np.stack(np.meshgrid(gx, g, g, indexing="ij"), -1).reshape(-1, 3)
    s = np.array([2 / (nx - 1), 2 / (n - 1), 2 / (n - 1)])
    d = (((c - z) / s) ** 2).sum(1) / 2
    b = np.exp(-(d - d.min()))
    v = np.zeros(len(m))
    v[roles[m] == "C"] = b / b.sum()
    return v


class CartPoleWall(gym.Wrapper):
    """CartPole-v1 with a reflecting wall at the centre line x = 0 (iteration 019). side 'R': the cart starts on the
    left half, x0 ~ -U(x0_lo, x0_hi), and only rightward pushes bring it to the centre; 'L': the mirror image; 'mix':
    R or L 50/50 per episode. Elastic wall: after a step that crosses x = 0, x -> -x and x_dot -> -x_dot (pole
    unchanged).
    Termination (|x| > 2.4 on the outer edge, |theta| > 12 deg), reward and the 500-step limit are CartPole-v1's. Every
    draw is from the environment's own np_random (seeded by reset(seed)), never the agent's rng. info['side'] is the
    episode's side, info['bounce'] marks a reflected step."""

    # gym.make checks the entry point's class-level metadata, which gym.Wrapper only defines per instance
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, side="mix", x0=(0.2, 1.2)):
        assert side in ("R", "L", "mix"), side
        super().__init__(gym.make("CartPole-v1"))
        self.side, self.x0, self.cur = side, x0, None

    def _sign(self):
        return -1.0 if self.cur == "R" else 1.0  # the half the cart lives on

    def reset(self, *, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)
        u = self.env.unwrapped
        self.cur = self.side if self.side != "mix" else ("R" if u.np_random.random() < 0.5 else "L")
        st = np.array(u.state, float)
        st[0] = self._sign() * u.np_random.uniform(*self.x0)
        u.state = st
        return st.astype(np.float32), info | {"side": self.cur}

    def step(self, action):
        o, r, term, trunc, info = self.env.step(action)
        u = self.env.unwrapped
        st = np.array(u.state, float)
        if self._sign() * st[0] < 0:
            st[0], st[1] = -st[0], -st[1]
            u.state = st
            o = st.astype(np.float32)
            info = info | {"bounce": True}
        return o, r, term, trunc, info | {"side": self.cur}


WALL_ENVS = {"R": "CartPoleWallR-v0", "L": "CartPoleWallL-v0", "mix": "CartPoleWallMix-v0", "std": "CartPole-v1"}
for _side, _id in WALL_ENVS.items():
    if _side != "std" and _id not in gym.registry:
        gym.register(_id, entry_point=CartPoleWall, kwargs=dict(side=_side))

# One controller over (x, theta, theta_dot), two latents, ONE action community of 2 x 16 neurons read out in halves
# (left = first 16, right = last 16); the environment is chosen per phase by experiments/wall_transfer.py.
XTASKS = {"CartPoleX1A": Task("CartPole-v1", 2, XGRID_NX * XGRID_N ** 2, 200, TASKS["CartPole"].reward, "xgrid",
                              a_split=True)}
ALL_TASKS = TASKS | XTASKS
