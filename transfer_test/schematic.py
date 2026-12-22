"""Draws transfer_test/design_schematic.png (python -m transfer_test.schematic)."""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .analysis import ARM_COLOR

HERE = pathlib.Path(__file__).resolve().parent
INK, MUTED = "#222222", "#666666"


def box(ax, x, y, w, h, text, fc="#f3f4f6", ec="#9aa1ab", fs=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight)


def arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3))


def network(ax, cx, cy, r=0.32):
    """C -> L1, L2, A1, A2 with L <-> A links (the five communities)."""
    pos = {"C": (cx - 1.0, cy), "L1": (cx, cy + 0.55), "L2": (cx, cy - 0.55), "A1": (cx + 1.0, cy + 0.55),
           "A2": (cx + 1.0, cy - 0.55)}
    col = {"C": "#d9e4f5", "L1": "#fde7c8", "L2": "#fde7c8", "A1": "#d8efdf", "A2": "#d8efdf"}
    for a, b in (("C", "L1"), ("C", "L2"), ("C", "A1"), ("C", "A2"), ("L1", "A1"), ("L1", "A2"), ("L2", "A1"),
                 ("L2", "A2"), ("A1", "A2"), ("L1", "L2")):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.plot([x0, x1], [y0, y1], color="#b8bec7", lw=1, zorder=1)
    for k, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), r, fc=col[k], ec="#7a828c", lw=1.2, zorder=2))
        ax.text(x, y, k, ha="center", va="center", fontsize=9, zorder=3)


def main():
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(-0.2, 7.2)
    ax.axis("off")
    ax.text(0.2, 6.9, "Transfer test: are the learned communities kept on a new two-action task?", fontsize=13,
            weight="bold", color=INK)
    # phase 0
    box(ax, 0.2, 3.4, 3.4, 3.1, "", fc="#f7f8fa")
    ax.text(1.85, 6.25, "Phase 0: source network", ha="center", fontsize=10, weight="bold")
    network(ax, 1.9, 5.15, r=0.28)
    ax.text(1.85, 3.75, "CartPole-v1, dynamic (λ 0.05)\n1500 episodes, 5 seeds, r = −1 on failure", ha="center",
            fontsize=8, color=MUTED)
    # arms
    arms = [("T", "source W, map term on"), ("Toff", "source W, map term off (λ 0)"),
            ("Tst", "source structure, fresh weights, λ on"), ("Tstoff", "source structure, fresh weights, λ 0"),
            ("sealed", "source W, only C → L plastic"), ("cont", "source W, more CartPole (drift)"),
            ("S", "fresh: the source's own initial W (same seed)"), ("S2", "fresh: another seed (seed + 1000)")]
    ax.text(5.62, 6.25, "Phase 1 arms (1000 episodes, 5 seeds each)", ha="center", fontsize=10, weight="bold")
    for i, (a, d) in enumerate(arms):
        y = 5.6 - i * 0.5
        box(ax, 3.95, y, 3.35, 0.4, f"{a}: {d}", fc="white", ec=ARM_COLOR[a], fs=7.5)
        if a not in ("S", "S2"):
            arrow(ax, 3.6, 5.15, 3.95, y + 0.2, color=ARM_COLOR[a])
    ax.text(1.9, 2.25, "Tst / Tstoff: synapses with W > 2e-3\nkeep existing with fresh U(0.5, 1.5)\n"
            "weights; pruned ones stay at the floor;\nbeta reset.\n\nAll transfer arms: critic, traces and\n"
            "task-rate schedule reset; controller\nreceptive fields swapped to the new\ntask (same 36 neurons)",
            ha="center", va="center", fontsize=7.5, color=MUTED)
    # conditions
    ax.text(10.0, 6.25, "New tasks (two actions each)", ha="center", fontsize=10, weight="bold")
    conds = [("CartPole, longer heavier pole", "dense + sparse", "as CartPole"),
             ("CartPole + stones", "dense + sparse", "as CartPole"),
             ("Pushed stick, 12° failure, stones", "dense + sparse", "(θ, ω)"),
             ("Pendulum swing-up, ±2 torque", "dense", "(θ, dθ/dt)"),
             ("Acrobot, ±1 torque", "dense", "(θ₁, θ₂)"),
             ("MountainCar, push L / R", "dense", "(x, v)")]
    for i, (n, r, inp) in enumerate(conds):
        y = 5.55 - i * 0.62
        box(ax, 7.75, y, 5.05, 0.5, f"{n}  ·  {r}  ·  input {inp}", fc="#fbfbfc", fs=8)
    arrow(ax, 7.32, 4.3, 7.72, 4.3)
    ax.text(10.25, 1.62, "dense: 1 − |θ| / θ_fail per step, −1 on failure (CartPole, stick);\n"
            "Pendulum cost / 16.3; Acrobot (tip height − 1) / 2;\nMountainCar energy shaping + 1 at the flag.\n"
            "sparse: −1 on failure only.", ha="center", fontsize=8, color=MUTED)
    # measures
    box(ax, 7.75, -0.1, 5.05, 1.5, "", fc="#f7f8fa")
    ax.text(7.95, 1.2, "Preserved? L/A part vs. the source network", fontsize=9, weight="bold")
    ax.text(7.95, -0.02, "• 4×4 block table distance (L1, L2, A1, A2 incl. links)\n• synapse-weight correlation\n"
            "• Louvain NMI vs source / intended communities\n• latent → action preference kept\n"
            "• L_W; training return, frozen test; drift compared with cont", fontsize=8, color=INK)
    fig.savefig(HERE / "design_schematic.png", dpi=170, bbox_inches="tight")


if __name__ == "__main__":
    main()
