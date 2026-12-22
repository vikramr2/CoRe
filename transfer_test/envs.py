"""The transfer test's environments (README.md): seven two-action tasks, each with a dense and/or a sparse reward,
and the controller's encoder for each.

Every environment has Discrete(2) actions (0 = push / torque one way, 1 = the other) and returns the designed reward
itself; the agent's r_f of Eq. 4c is that reward unchanged (tasks registered by run.py). Every draw is from the
environment's own np_random (seeded by reset(seed)). info['success'] marks the step that reaches the goal (Acrobot,
MountainCar), info['fell'] a failure termination (CartPole variants, stick), info['stone'] a stone hit.

  cp_long      CartPole-v1 with a longer, heavier pole (half-length 0.5 -> 1.0 m, pole mass 0.1 -> 0.2 kg)
  cp_stones    CartPole-v1 physics with stones: per step with probability DT / CP_STONE_GAP, theta_dot is kicked away
               from upright by U(CP_KICK)
  stick        the pushed stick (initialisation_prelim_test.stick_env physics) with no wall, ONE push strength
               (STICK_FORCE, left / right), start |theta0| <= STICK_START, failure at 12 deg, the prelim's stones
  pendulum     Gymnasium Pendulum-v1 with torque -2 / +2 only
  acrobot      Gymnasium Acrobot-v1 with torque -1 / +1 only (the zero-torque action dropped)
  mountaincar  Gymnasium MountainCar-v0 with push left / right only (no-push dropped), 1000-step limit

Rewards (r per step):
  dense, CartPole variants   survival form: 1 - |theta| / 0.21 per step (in [0, 1]), -1 on the failing step (staying up
                             always pays; a per-step penalty would make falling fast optimal)
  sparse, CartPole variants  -1 on the failing step, 0 otherwise (CartPole's r_f in CoRe)
  dense, stick               1 - |theta| / 12 deg per step, -1 on the failing step
  sparse, stick              -1 on the failing step
  dense, pendulum            Pendulum-v1's reward -(theta^2 + 0.1 theta_dot^2 + 0.001 u^2) / PEND_MAX, in [-1, 0]
  dense, acrobot             (h - 1) / 2 in [-1, 0], h = (-cos th1 - cos(th1 + th2)) / 2 the tip height (in [-1, 1]);
                             the episode ends at Acrobot's goal (2h > 1). Shifted below 0 so that ending at the goal is
                             never worse than staying up
  dense, mountaincar         potential-based shaping Phi(s') - Phi(s) (Ng, Harada & Russell 1999, gamma 1) with Phi the
                             mechanical energy scaled to [0, 1] between the valley floor at rest and the flag at rest,
                             plus +1 on reaching the flag (Phi = 0 at the terminal state, so the flag pays 1 - Phi(s))

Controller encoder: the 6 x 6 Gaussian grid of core.cartpole_stimulus (sigma 0.4 on [-1, 1]^2) over two scaled
variables per task (ENCODERS); for the CartPole variants it IS core.cartpole_stimulus (theta / 0.21, theta_dot / 3.5),
the source network's encoder."""
import math

import gymnasium as gym
import numpy as np

from initialisation_prelim_test import stick_env as se

DT = 0.02
CP_STONE_GAP, CP_KICK = 2.0, (0.5, 1.5)  # CartPole stones: mean seconds between stones, kick size (rad/s)
CP_FAIL = 12 * 2 * math.pi / 360  # CartPole-v1's theta threshold (0.2094 rad)
STICK_FORCE, STICK_FAIL, STICK_START = 6.0, math.radians(12.0), math.radians(3.0)
STICK_OMEGA0 = 0.2  # |omega0| <= this (rad/s)
STICK_KICK = (se.KICK_LO, se.KICK_HI)  # the prelim's stones (calibrated against a PD controller: README.md)
PEND_MAX = math.pi ** 2 + 0.1 * 8 ** 2 + 0.001 * 2 ** 2  # Pendulum-v1's largest cost (16.27)
MC_STEPS, MC_GOAL = 1000, 0.5
MAX_STEPS = 500


def kick_away(rng, theta, lo_hi):
    """A stone's kick: U(lo, hi) away from upright (towards the side the pole leans; a random side when upright)."""
    s = math.copysign(1.0, theta) if theta != 0 else (1.0 if rng.random() < 0.5 else -1.0)
    return s * rng.uniform(*lo_hi)


class CartPoleVar(gym.Wrapper):
    """CartPole-v1 with physics 'long' or 'std', stones on / off and reward 'dense' / 'sparse' (module doc)."""
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, physics="long", stones=False, reward="dense"):
        assert physics in ("long", "std") and reward in ("dense", "sparse"), (physics, reward)
        super().__init__(gym.make("CartPole-v1", max_episode_steps=MAX_STEPS))
        u = self.env.unwrapped
        if physics == "long":
            u.length, u.masspole = 1.0, 0.2  # half-length (m), pole mass (kg)
            u.total_mass, u.polemass_length = u.masspole + u.masscart, u.masspole * u.length
        self.stones, self.reward_mode = stones, reward

    def step(self, action):
        o, _, term, trunc, info = self.env.step(int(action))
        u = self.env.unwrapped
        stone = False
        if self.stones and not term and u.np_random.random() < DT / CP_STONE_GAP:
            st = np.array(u.state, float)
            st[3] += kick_away(u.np_random, st[2], CP_KICK)
            u.state, o, stone = st, st.astype(np.float32), True
        r = -1.0 if term else 0.0
        if self.reward_mode == "dense" and not term:
            r = 1.0 - min(abs(float(o[2])), CP_FAIL) / CP_FAIL
        return o, r, term, trunc, info | {"fell": bool(term), "stone": stone, "success": False}


class StickPush(gym.Env):
    """The pushed stick on its pivot, no wall, two actions (push left / right at STICK_FORCE, at 3/4 length), start
    near upright, failure at |theta| >= STICK_FAIL, the prelim's stones (module doc). Observation (theta, omega)."""
    metadata = {"render_modes": [], "render_fps": int(1 / DT)}

    def __init__(self, reward="dense", max_steps=MAX_STEPS, kick=STICK_KICK):
        assert reward in ("dense", "sparse"), reward
        self.reward_mode, self.max_steps, self.kick = reward, max_steps, kick
        self.action_space = gym.spaces.Discrete(2)
        hi = np.array([STICK_FAIL, se.OMEGA_MAX], np.float32)
        self.observation_space = gym.spaces.Box(-hi, hi, dtype=np.float32)
        self.theta = self.omega = 0.0
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.theta = self.np_random.uniform(-STICK_START, STICK_START)
        self.omega = self.np_random.uniform(-STICK_OMEGA0, STICK_OMEGA0)
        self.t = 0
        return np.array([self.theta, self.omega], np.float32), {}

    def step(self, action):
        F = STICK_FORCE if int(action) == 1 else -STICK_FORCE
        self.omega += (se.M_STICK * se.G * se.L_STICK / 2 * math.sin(self.theta) + F * se.ARM) / se.I_STICK * DT
        stone = bool(self.np_random.random() < DT / se.STONE_GAP)
        if stone:
            self.omega += kick_away(self.np_random, self.theta, self.kick)
        self.theta += self.omega * DT
        self.t += 1
        term = abs(self.theta) >= STICK_FAIL
        r = -1.0 if term else 0.0
        if self.reward_mode == "dense" and not term:
            r = 1.0 - min(abs(self.theta), STICK_FAIL) / STICK_FAIL
        o = np.array([self.theta, self.omega], np.float32)
        return o, r, term, (not term) and self.t >= self.max_steps, {"fell": term, "stone": stone, "success": False}


class Pendulum2(gym.Wrapper):
    """Pendulum-v1 (200 steps), actions 0 / 1 = torque -2 / +2, reward scaled to [-1, 0]."""
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self):
        super().__init__(gym.make("Pendulum-v1"))
        self.action_space = gym.spaces.Discrete(2)

    def step(self, action):
        o, r, term, trunc, info = self.env.step(np.array([2.0 if int(action) == 1 else -2.0], np.float32))
        return o, float(r) / PEND_MAX, term, trunc, info | {"fell": False, "stone": False, "success": False}


class Acrobot2(gym.Wrapper):
    """Acrobot-v1 (500 steps), actions 0 / 1 = torque -1 / +1, the shifted tip-height reward (module doc)."""
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(self):
        super().__init__(gym.make("Acrobot-v1"))
        self.action_space = gym.spaces.Discrete(2)

    def step(self, action):
        o, _, term, trunc, info = self.env.step(2 if int(action) == 1 else 0)
        h = (-o[0] - (o[0] * o[2] - o[1] * o[3])) / 2  # cos(a + b) = cos a cos b - sin a sin b
        return o, (float(h) - 1) / 2, term, trunc, info | {"fell": False, "stone": False, "success": bool(term)}


def mc_energy(x, v):
    """MountainCar's mechanical energy per unit mass in its own units (gravity 0.0025, height sin(3x) / 3)."""
    return 0.0025 * math.sin(3 * x) / 3 + v * v / 2


MC_E0, MC_E1 = mc_energy(-math.pi / 6, 0.0), mc_energy(MC_GOAL, 0.0)  # valley floor at rest, flag at rest


class MountainCar2(gym.Wrapper):
    """MountainCar-v0 with a MC_STEPS limit, actions 0 / 1 = push left / right, the energy-shaped reward."""
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self):
        super().__init__(gym.make("MountainCar-v0", max_episode_steps=MC_STEPS))
        self.action_space = gym.spaces.Discrete(2)
        self.phi0 = 0.0

    @staticmethod
    def phi(o):
        return (mc_energy(float(o[0]), float(o[1])) - MC_E0) / (MC_E1 - MC_E0)

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        self.phi0 = self.phi(o)
        return o, info

    def step(self, action):
        o, _, term, trunc, info = self.env.step(2 if int(action) == 1 else 0)
        phi1 = 0.0 if term else self.phi(o)
        r = phi1 - self.phi0 + (1.0 if term else 0.0)
        self.phi0 = phi1
        return o, r, term, trunc, info | {"fell": False, "stone": False, "success": bool(term)}


# condition -> (env id, entry point, kwargs)
CONDS = {
    "cp_long_dense": (CartPoleVar, dict(physics="long", reward="dense")),
    "cp_long_sparse": (CartPoleVar, dict(physics="long", reward="sparse")),
    "cp_stones_dense": (CartPoleVar, dict(physics="std", stones=True, reward="dense")),
    "cp_stones_sparse": (CartPoleVar, dict(physics="std", stones=True, reward="sparse")),
    "stick_dense": (StickPush, dict(reward="dense")),
    "stick_sparse": (StickPush, dict(reward="sparse")),
    "pendulum_dense": (Pendulum2, {}),
    "acrobot_dense": (Acrobot2, {}),
    "mountaincar_dense": (MountainCar2, {}),
}
ENV_IDS = {c: f"Transfer-{c}-v0" for c in CONDS}
for _c, (_ep, _kw) in CONDS.items():
    if ENV_IDS[_c] not in gym.registry:
        gym.register(ENV_IDS[_c], entry_point=_ep, kwargs=_kw, disable_env_checker=True)


def _acrobot(o):
    return math.atan2(o[1], o[0]) / math.pi, math.atan2(o[3], o[2]) / math.pi  # th1, th2 in [-1, 1]


ENCODERS = {  # task -> observation -> the two variables of the 6 x 6 grid, scaled to [-1, 1] (clipped by the grid)
    "cp": lambda o: (o[2] / 0.21, o[3] / 3.5),  # = core.cartpole_stimulus
    "stick": lambda o: (o[0] / STICK_FAIL, o[1] / 3.0),
    "pendulum": lambda o: (math.atan2(o[1], o[0]) / math.pi, o[2] / 8.0),
    "acrobot": _acrobot,
    "mountaincar": lambda o: ((o[0] + 0.3) / 0.9, o[1] / 0.07),
}


def encoder_of(cond):
    return ENCODERS[cond.split("_")[0]]


def grid_stimulus(z, m, roles, n=6, sigma=0.4):
    """core.cartpole_stimulus on already-scaled variables z: Gaussian RFs on an n x n grid over [-1, 1]^2, z clipped,
    v sums to 1 over the controller."""
    x = np.clip(np.asarray(z, float), -1, 1)
    g = np.linspace(-1, 1, n)
    c = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    b = np.exp(-((c - x) ** 2).sum(1) / (2 * sigma ** 2))
    v = np.zeros(len(m))
    v[roles[m] == "C"] = b / b.sum()
    return v
