"""The pushed stick with an elastic centre wall (initialisation prelim test; README.md, task_schematic.png).

A uniform stiff stick (length L, mass M) on a fixed pivot at x = 0; theta is the angle from vertical (theta < 0: leaning
left), omega its angular velocity. The agent pushes perpendicular to the stick at 3/4 of its length with one of three
strengths, so the torque is +-F * 0.75 L (sign: towards +theta for a right push). Gravity: M g (L / 2) sin(theta).
Dynamics: I omega' = M g (L / 2) sin(theta) + tau, I = M L^2 / 3, semi-implicit Euler with DT.

side 'R': the stick starts on the left (theta0 in -[START_LO, START_HI]); an elastic wall exactly at vertical keeps it
on the left (crossing theta = 0: theta -> -theta, omega -> -omega). Actions (Discrete(4)): 0 none, 1-3 push right
weak / medium / strong. side 'L': mirror start and wall; actions Discrete(7): 0 none, 1-3 push left weak / medium /
strong, 4-6 push right weak / medium / strong (a right push drives the stick away from its wall). side 'mix': no
wall, random start side, the 7 actions.

Stone: dropped at x = 0 at random times (per step with probability DT / STONE_GAP); the impact kicks omega away from
upright by U(KICK_LO, KICK_HI) (towards the side the stick leans; a random side when exactly upright), so holding the
stick upright never ends the task. Reward per step: +1 if |theta| <= BAND, minus PUSH_COST[level] for any push
(everywhere). The episode terminates when the stick falls flat (|theta| >= 90 deg) and is truncated at MAX_STEPS.
Every draw is from the environment's np_random (seeded by reset(seed)). Observation: (theta, omega).
Shaping (off by default; shaping='angle'): potential-based reward shaping (Ng, Harada & Russell 1999), r += c (gamma
Phi(s') - Phi(s)) with Phi = 1 - |theta| / 90 deg (1 upright, 0 flat) and Phi = 0 at the terminal (fallen) state, so
falling earns no shaping bonus. Over an episode the shaping terms telescope (moving towards upright and back again earns
nothing net), so the optimal policy of the discounted task is unchanged; it only adds a dense signal for progress
towards upright. gamma defaults to 1 (exact telescoping: every episode that ends in a fall sums to -c Phi(s0)); with the
agent's gamma < 1 the term c (gamma - 1) Phi per step makes falling fast cheaper than falling slowly, which a pilot
showed pushes the policy away from upright. info['task_reward'] is the unshaped reward. start: the |theta0| range in
degrees (default 50-80).
info: side, in_band, stone (a stone hit this step), bounce (wall reflection this step), force (signed push, N)."""
import math

import gymnasium as gym
import numpy as np

L_STICK, M_STICK, G, DT = 1.0, 1.0, 9.81, 0.02
I_STICK = M_STICK * L_STICK ** 2 / 3
ARM = 0.75 * L_STICK
FORCES = (3.0, 6.0, 12.0)  # N: weak holds the stick to ~27 deg, medium to ~66 deg, strong lifts it from flat
PUSH_COST = (0.0125, 0.025, 0.05)  # per step, any position (0.05 x F / F_strong)
BAND = math.radians(5.0)
START_LO, START_HI, OMEGA0 = math.radians(50.0), math.radians(80.0), 1.0  # |theta0| range, |omega0| <= OMEGA0 rad/s
START_DEG = (50.0, 80.0)  # the default |theta0| range in degrees (StickWall(start=...))
STONE_GAP, KICK_LO, KICK_HI = 2.0, 0.5, 2.0  # mean seconds between stones; kick size (rad/s)
MAX_STEPS = 2000
FLAT = math.pi / 2
OMEGA_MAX = 8.0  # observation bound (rad/s); the encoder's range


class StickWall(gym.Env):
    metadata = {"render_modes": [], "render_fps": int(1 / DT)}

    def __init__(self, side="mix", max_steps=MAX_STEPS, shaping="none", shaping_c=1.0, gamma=1.0,
                 start=START_DEG):
        assert side in ("R", "L", "mix"), side
        assert shaping in ("none", "angle"), shaping
        self.side, self.max_steps = side, max_steps
        self.shaping, self.shaping_c, self.gamma = shaping, shaping_c, gamma
        self.start = (math.radians(start[0]), math.radians(start[1]))  # |theta0| range (deg in, rad kept)
        self.action_space = gym.spaces.Discrete(4 if side == "R" else 7)
        hi = np.array([FLAT, OMEGA_MAX], np.float32)
        self.observation_space = gym.spaces.Box(-hi, hi, dtype=np.float32)
        self.theta = self.omega = 0.0
        self.t, self.cur = 0, side

    def decode(self, a):
        """Action index -> signed force (N) and strength level (or None)."""
        a = int(a)
        if a == 0:
            return 0.0, None
        if self.side == "R":
            return FORCES[a - 1], a - 1
        lvl = (a - 1) % 3
        return (-1.0 if a <= 3 else 1.0) * FORCES[lvl], lvl

    def _obs(self):
        return np.array([self.theta, self.omega], np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        self.cur = self.side if self.side != "mix" else ("R" if r.random() < 0.5 else "L")
        sgn = -1.0 if self.cur == "R" else 1.0  # R: the stick lives on the left
        self.theta = sgn * r.uniform(*self.start)
        self.omega = r.uniform(-OMEGA0, OMEGA0)
        self.t = 0
        return self._obs(), {"side": self.cur}

    def phi(self):
        """Shaping potential: 1 upright, 0 flat."""
        return 1.0 - abs(self.theta) / FLAT

    def step(self, action):
        phi0 = self.phi()
        F, lvl = self.decode(action)
        acc = (M_STICK * G * L_STICK / 2 * math.sin(self.theta) + F * ARM) / I_STICK
        self.omega += acc * DT
        stone = bool(self.np_random.random() < DT / STONE_GAP)
        if stone:
            s = math.copysign(1.0, self.theta) if self.theta != 0 else (1.0 if self.np_random.random() < 0.5 else -1.0)
            self.omega += s * self.np_random.uniform(KICK_LO, KICK_HI)
        self.theta += self.omega * DT
        bounce = False
        if self.side != "mix":
            sgn = -1.0 if self.side == "R" else 1.0
            if sgn * self.theta < 0:  # crossed the wall at vertical: elastic reflection
                self.theta, self.omega, bounce = -self.theta, -self.omega, True
        self.t += 1
        term = abs(self.theta) >= FLAT
        if term:
            self.theta = math.copysign(FLAT, self.theta)
        in_band = abs(self.theta) <= BAND
        r = float(in_band) - (PUSH_COST[lvl] if lvl is not None else 0.0)
        shape = self.shaping_c * (self.gamma * (0.0 if term else self.phi()) - phi0) if self.shaping == "angle" else 0.0
        info = {"side": self.cur, "in_band": in_band, "stone": stone, "bounce": bounce, "force": F, "task_reward": r,
                "shaping": shape}
        return self._obs(), r + shape, term, (not term) and self.t >= self.max_steps, info


ENVS = {"R": "StickWallR-v0", "L": "StickWallL-v0", "mix": "StickMix-v0"}
for _side, _id in ENVS.items():
    if _id not in gym.registry:
        gym.register(_id, entry_point=StickWall, kwargs=dict(side=_side))
