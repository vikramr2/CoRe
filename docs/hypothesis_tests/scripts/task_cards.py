"""Cartoon cards of the transfer-test tasks and the wall CartPole (python figs/task_cards.py OUT.pdf)."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle  # noqa: E402

plt.rcParams.update({"font.size": 7.5})
INK, RED, BLUE, GREEN, GREY = "#222", "#d0482a", "#2a6fdb", "#3a9e5c", "#888"


def arrow(ax, p0, p1, c, lw=1.6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10, color=c, lw=lw))


def cartpole(ax, title, sub, long=False, stones=False, wall=False):
    ax.plot([-2.6, 2.6], [0, 0], color=INK, lw=1)
    cx = -0.9 if wall else 0
    ax.add_patch(Rectangle((cx - .45, 0.05), .9, .4, fc="#ddd", ec=INK))
    L = 2.4 if long else 1.4
    th = np.radians(12)
    ax.plot([cx, cx + L * np.sin(th)], [.45, .45 + L * np.cos(th)], color=INK, lw=3 if long else 2.4,
            solid_capstyle="round")
    arrow(ax, (cx - .5, .25), (cx - 1.3, .25), BLUE)
    arrow(ax, (cx + .5, .25), (cx + 1.3, .25), RED)
    if stones:
        ax.add_patch(plt.Circle((cx + L * np.sin(th) + .05, .45 + L * np.cos(th) + .45), .12, color="#8b5a2b"))
        arrow(ax, (cx + L * np.sin(th) + .05, .45 + L * np.cos(th) + .3), (cx + L * np.sin(th) + .02,
              .45 + L * np.cos(th) + .05), "#8b5a2b", 1)
    if wall:
        ax.plot([0, 0], [0, 2.4], color=GREY, lw=3)
        ax.text(0.08, 2.3, "elastic wall x = 0", fontsize=6.5, color=GREY)
    ax.text(.5, -.02, sub, ha="center", va="top", fontsize=6.8, transform=ax.transAxes)
    ax.set_title(title, fontsize=8.5)


def stick(ax):
    ax.plot([-2, 2], [0, 0], color=INK, lw=1)
    th = np.radians(8)
    tip = (2.2 * np.sin(th), 2.2 * np.cos(th))
    ax.plot([0, tip[0]], [0, tip[1]], color=INK, lw=3, solid_capstyle="round")
    ax.plot(0, 0, "o", color=INK, ms=5)
    p = (0.75 * tip[0], 0.75 * tip[1])
    arrow(ax, (p[0] - .08, p[1]), (p[0] - .9, p[1] - .1), BLUE)
    arrow(ax, (p[0] + .08, p[1]), (p[0] + .9, p[1] + .1), RED)
    for s in (-1, 1):
        a = np.radians(12) * s
        ax.plot([0, 2.4 * np.sin(a)], [0, 2.4 * np.cos(a)], color=GREY, lw=.7, ls="--")
    ax.add_patch(plt.Circle((tip[0] + .1, tip[1] + .45), .12, color="#8b5a2b"))
    ax.text(1.05, 2.3, "±12° fail", fontsize=6.5, color=GREY)
    ax.text(.5, -.02, "push ⊥ at ¾ length, 6 N left / right; stones; start |θ₀| ≤ 3°\n"
            "input (θ, ω); dense 1 − |θ|/12° per step, −1 on fall; sparse −1 on fall", ha="center", va="top", fontsize=6.8, transform=ax.transAxes)
    ax.set_title("pushed stick, two actions (stick_*)", fontsize=8.5)


def pendulum(ax):
    th = np.radians(150)
    tip = (1.6 * np.sin(th), 1.6 * np.cos(th))
    ax.plot([0, tip[0]], [0, tip[1]], color=INK, lw=3, solid_capstyle="round")
    ax.plot(0, 0, "o", color=INK, ms=5)
    ax.add_patch(Arc((0, 0), .9, .9, theta1=20, theta2=160, color=RED, lw=1.5))
    ax.add_patch(Arc((0, 0), 1.3, 1.3, theta1=200, theta2=340, color=BLUE, lw=1.5))
    ax.plot([0, 0], [0, 1.8], color=GREY, ls="--", lw=.7)
    ax.text(.08, 1.7, "upright", fontsize=6.5, color=GREY)
    ax.text(.5, -.02, "torque −2 / +2; 200 steps, no failure\ninput (θ, θ̇); dense: Gymnasium cost / 16.27",
            ha="center", va="top", fontsize=6.8, transform=ax.transAxes)
    ax.set_title("Pendulum swing-up (pendulum_dense)", fontsize=8.5)


def acrobot(ax):
    t1, t2 = np.radians(160), np.radians(40)
    p1 = (np.sin(t1), np.cos(t1))
    p2 = (p1[0] + np.sin(t1 + t2), p1[1] + np.cos(t1 + t2))
    ax.plot([0, p1[0], p2[0]], [0, p1[1], p2[1]], color=INK, lw=3, solid_capstyle="round")
    ax.plot(0, 0, "o", color=INK, ms=5)
    ax.plot(*p1, "o", color=RED, ms=5)
    ax.add_patch(Arc(p1, .6, .6, theta1=0, theta2=180, color=RED, lw=1.5))
    ax.plot([-2, 2], [1, 1], color=GREEN, ls="--", lw=.8)
    ax.text(-1.95, 1.08, "goal: tip above this line", fontsize=6.5, color=GREEN)
    ax.text(.5, -.02, "torque −1 / +1 at the middle joint; 500 steps, ends at the goal\n"
            "input (θ₁, θ₂); dense (h − 1)/2, h = tip height", ha="center", va="top", fontsize=6.8, transform=ax.transAxes)
    ax.set_title("Acrobot (acrobot_dense)", fontsize=8.5)


def mountaincar(ax):
    x = np.linspace(-1.2, 0.6, 200)
    ax.plot(x, np.sin(3 * x) * .45 + .55, color=INK, lw=1.2)
    cx = -0.5
    ax.add_patch(Rectangle((cx - .07, np.sin(3 * cx) * .45 + .55), .14, .08, fc="#ddd", ec=INK))
    arrow(ax, (cx - .1, .25), (cx - .35, .25), BLUE)
    arrow(ax, (cx + .1, .25), (cx + .35, .25), RED)
    ax.plot([0.5, 0.5], [0.99, 1.25], color=GREEN, lw=1.2)
    ax.add_patch(plt.Polygon([[0.5, 1.25], [0.62, 1.2], [0.5, 1.15]], color=GREEN))
    ax.text(.5, -.02, "push left / right; 1000 steps, ends at the flag\n"
            "input (x, v); dense: energy shaping Φ(s′) − Φ(s), +1 at the flag", ha="center", va="top", fontsize=6.8, transform=ax.transAxes)
    ax.set_title("MountainCar (mountaincar_dense)", fontsize=8.5)


fig, axs = plt.subplots(2, 3, figsize=(11, 7.4), gridspec_kw=dict(hspace=.55))
cartpole(axs[0, 0], "CartPole-v1 (source, phase 0; and cont)",
         "push cart left / right (10 N); input (θ, θ̇)\nr = −1 on fall (|θ| > 12° or |x| > 2.4); 500 steps")
cartpole(axs[0, 1], "CartPole, long heavy pole / + stones (cp_*)",
         "pole half-length 0.5 → 1.0 m, mass 0.1 → 0.2 kg (cp_long);\nstones kick θ̇ by U(0.5, 1.5) rad/s (cp_stones)\n"
         "dense 1 − |θ|/0.21 per step, −1 on fall; sparse −1 on fall", long=True, stones=True)
stick(axs[0, 2])
pendulum(axs[1, 0])
acrobot(axs[1, 1])
mountaincar(axs[1, 2])
LIM = {(0, 0): ((-2.7, 2.7), (-.2, 2.9)), (0, 1): ((-2.7, 2.7), (-.2, 3.3)), (0, 2): ((-2.2, 2.2), (-.2, 2.9)),
       (1, 0): ((-2, 2), (-1.9, 2)), (1, 1): ((-2.1, 2.1), (-2.1, 1.6)), (1, 2): ((-1.25, .7), (-.05, 1.3))}
for (i, j), (xl, yl) in LIM.items():
    axs[i, j].set_xlim(*xl)
    axs[i, j].set_ylim(*yl)
    axs[i, j].axis("off")
h = [plt.Line2D([], [], color=BLUE, lw=1.6, label="action 0"), plt.Line2D([], [], color=RED, lw=1.6, label="action 1"),
     plt.Line2D([], [], color="#8b5a2b", marker="o", ls="", label="stone")]
fig.legend(handles=h, loc="upper center", ncol=3)
fig.savefig(sys.argv[1], bbox_inches="tight")

fig, ax = plt.subplots(figsize=(4.2, 2.6))
cartpole(ax, "CartPole with a centre wall (R episode)",
         "cart starts on the left half; elastic wall at x = 0 (x → −x, ẋ → −ẋ)\n"
         "L episode: mirror image; standard: no wall; input (x, θ, θ̇)", wall=True)
ax.set_xlim(-2.7, 2.7)
ax.set_ylim(-.2, 2.6)
ax.axis("off")
fig.savefig(sys.argv[1].replace(".pdf", "_wall.pdf"), bbox_inches="tight")
