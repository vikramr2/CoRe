"""All figures for docs/hypothesis_tests (run from the repo root: python figs/make_figs.py OUTDIR)."""
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
                     "legend.frameon": False, "legend.fontsize": 7, "figure.dpi": 150})
BLUE, ORANGE, GREY = "#2a6fdb", "#e0642a", "#888888"
PXS = (0.5, 0.25, 0.005)
LS = {0.5: "-", 0.25: "--", 0.005: ":"}
TASKS = {"R": 200, "L": 200, "mix": 400}
SEEDC = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]  # seed 0-4
ARMC = {"T": "#2a6fdb", "Toff": "#e07b39", "sealed": "#3a9e5c", "S": "#8a63c9", "cont": "#888888", "source": "#222222",
        "Tst": "#0b8a8a", "Tstoff": "#c9a227", "S2": "#d6457f"}
TARMS = ("T", "Toff", "Tst", "Tstoff", "sealed", "S", "S2")


def rmean(x, w=20):
    x = np.asarray(x, float)
    c = np.cumsum(np.r_[0, x])
    return np.array([(c[i + 1] - c[max(0, i + 1 - w)]) / (i + 1 - max(0, i + 1 - w)) for i in range(len(x))])


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ grid learning curves
def grid_curves(G, name, cap_label, lats=("lat", "noL")):
    fig, axs = plt.subplots(len(lats), 3, figsize=(10, 2.6 * len(lats)), sharey="col", squeeze=False)
    for j, (task, n) in enumerate(TASKS.items()):
        for i, lat in enumerate(lats):
            ax = axs[i, j]
            for k, col in (("1", BLUE), ("3", ORANGE)):
                for px in PXS:
                    R = [json.load(open(f))["returns"] for f in sorted(glob.glob(f"{G}/{task}_px{px:g}_a{k}_{lat}/s*.json"))
                         if not os.path.basename(f).startswith("eval")]
                    if not R:
                        continue
                    y = np.mean([rmean(r) for r in R], 0)
                    ax.plot(np.arange(1, len(y) + 1), y, color=col, ls=LS[px], lw=1.2)
            ax.set_title(f"{task}, {'with' if lat == 'lat' else 'no'} latents")
            ax.set_xlabel("episode")
            if j == 0:
                ax.set_ylabel(f"training return\n(20-ep running mean, mean of 5 seeds)")
    h = [plt.Line2D([], [], color=BLUE, label="A one community"), plt.Line2D([], [], color=ORANGE, label="A split none/L/R")]
    h += [plt.Line2D([], [], color="k", ls=LS[p], label=f"p_cross {p:g}") for p in PXS]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(cap_label, y=1.08, fontsize=9)
    fig.tight_layout()
    save(fig, name)


def read_summary(G):
    return list(csv.DictReader(open(f"{G}/summary.csv")))


def grid_structure(G, name):
    rows = read_summary(G)
    mets = [("L_W", "L_W (bits)"), ("A_LR", "A_LR"), ("into_C", "share of W into C")]
    fig, axs = plt.subplots(len(mets), 3, figsize=(10, 6.4))
    for j, task in enumerate(TASKS):
        for i, (m, lab) in enumerate(mets):
            ax = axs[i, j]
            x = 0
            ticks = []
            for px in PXS:
                for k, col in (("1", BLUE), ("3", ORANGE)):
                    for lat, mk in (("2", "o"), ("0", "x")):
                        v = [float(r[m]) for r in rows if r["task"] == task and float(r["p_cross"]) == px
                             and r["a_split"] == k and r["latents"] == lat]
                        if v:
                            ax.plot(np.full(len(v), x) + np.linspace(-.15, .15, len(v)), v, mk, color=col, ms=3.5,
                                    mfc="none" if mk == "o" else col)
                        x += 1
                ticks.append(x - 2.5)
                x += 1
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"p_cross\n{p:g}" for p in PXS])
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(task)
    h = [plt.Line2D([], [], color=BLUE, marker="s", ls="", label="A one community"),
         plt.Line2D([], [], color=ORANGE, marker="s", ls="", label="A split none/L/R"),
         plt.Line2D([], [], color="k", marker="o", mfc="none", ls="", label="with latents"),
         plt.Line2D([], [], color="k", marker="x", ls="", label="no latents")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    save(fig, name)


def grid_inband(G, name):
    rows = read_summary(G)
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for j, task in enumerate(TASKS):
        ax = axs[j]
        x, ticks = 0, []
        for px in PXS:
            for k, col in (("1", BLUE), ("3", ORANGE)):
                for lat, mk in (("2", "o"), ("0", "x")):
                    v = [float(r["in_band"]) for r in rows if r["task"] == task and float(r["p_cross"]) == px
                         and r["a_split"] == k and r["latents"] == lat and r.get("in_band")]
                    if v:
                        ax.plot(np.full(len(v), x) + np.linspace(-.15, .15, len(v)), v, mk, color=col, ms=3.5,
                                mfc="none" if mk == "o" else col)
                    x += 1
            ticks.append(x - 2.5)
            x += 1
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"p_cross {p:g}" for p in PXS])
        ax.set_title(task)
        ax.axhline(0.5, color=GREY, lw=0.6, ls="--")
    axs[0].set_ylabel("frozen test: fraction of\nsteps in the ±5° band")
    h = [plt.Line2D([], [], color=BLUE, marker="s", ls="", label="A one community"),
         plt.Line2D([], [], color=ORANGE, marker="s", ls="", label="A split none/L/R"),
         plt.Line2D([], [], color="k", marker="o", mfc="none", ls="", label="with latents"),
         plt.Line2D([], [], color="k", marker="x", ls="", label="no latents"),
         plt.Line2D([], [], color=GREY, ls="--", label="0.5 (kept threshold)")]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, name)


def grid_latents(G, name):
    rows = [r for r in read_summary(G) if r["latents"] == "2" and r.get("pref_L1")]
    fig, axs = plt.subplots(2, 3, figsize=(10, 6))
    cols = {0.5: "#1b9e77", 0.25: "#7570b3", 0.005: "#d95f02"}
    for j, task in enumerate(TASKS):
        for r in [r for r in rows if r["task"] == task]:
            px, mk = float(r["p_cross"]), ("o" if r["a_split"] == "1" else "^")
            for lk in ("L1", "L2"):
                axs[0, j].plot(float(r[f"pref0_{lk}"]), float(r[f"pref_{lk}"]), mk, color=cols[px], ms=4, mfc="none",
                               alpha=.8)
                axs[1, j].plot(float(r[f"toA0_{lk}"]), float(r[f"toA_{lk}"]), mk, color=cols[px], ms=4, mfc="none",
                               alpha=.8)
        axs[0, j].plot([-1, 1], [-1, 1], color=GREY, lw=.6)
        axs[0, j].set_xlim(-1.05, 1.05)
        axs[0, j].set_ylim(-1.05, 1.05)
        axs[1, j].plot([0, .3], [0, .3], color=GREY, lw=.6)
        axs[0, j].set_title(task)
        axs[0, j].set_xlabel("pref at episode 0")
        axs[1, j].set_xlabel("share of latent output to A, episode 0")
    axs[0, 0].set_ylabel("pref at the end\n(+1: all to A-R, −1: all to A-L)")
    axs[1, 0].set_ylabel("share of latent output to A, end")
    h = [plt.Line2D([], [], color=c, marker="s", ls="", label=f"p_cross {p:g}") for p, c in cols.items()]
    h += [plt.Line2D([], [], color="k", marker="o", mfc="none", ls="", label="A one community"),
          plt.Line2D([], [], color="k", marker="^", mfc="none", ls="", label="A split"),
          plt.Line2D([], [], color=GREY, label="y = x")]
    fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    save(fig, name)


# ------------------------------------------------------------------ sequential runs (stick R->L->mix; wall CartPole)
def seq(dirn, name, phase_names, metrics):
    files = sorted(glob.glob(f"{dirn}/s*.json"))
    files = [f for f in files if not os.path.basename(f).startswith("eval")]
    snaps = list(csv.DictReader(open(f"{dirn}/analysis/snapshots.csv")))
    fig, axs = plt.subplots(1, 1 + len(metrics), figsize=(3.4 * (1 + len(metrics)), 2.8))
    ax = axs[0]
    bounds = None
    for f in files:
        j = json.load(open(f))
        ax.plot(np.arange(1, len(j["returns"]) + 1), rmean(j["returns"]), lw=0.8, alpha=.8,
                color=SEEDC[int(j["seed"])], label=f"seed {j['seed']}")
        bounds = np.cumsum([p[1] for p in j["phases"]])[:-1]
    for b in bounds:
        for a in axs:
            a.axvline(b, color=GREY, lw=.6, ls="--")
    ax.set_xlabel("episode")
    ax.set_ylabel("training return (20-ep running mean)")
    ax.set_title("training return")
    for a, (m, lab) in zip(axs[1:], metrics):
        for s in sorted({r["seed"] for r in snaps}):
            rr = [r for r in snaps if r["seed"] == s]
            a.plot([int(r["episode"]) for r in rr], [float(r[m]) for r in rr], "-o", ms=2.5, lw=.8,
                   color=SEEDC[int(s)])
        a.set_xlabel("episode")
        a.set_ylabel(lab)
    seeds = sorted(int(json.load(open(f))["seed"]) for f in files)
    fig.legend(handles=[plt.Line2D([], [], color=SEEDC[k], lw=2.5, marker="o", ms=4) for k in seeds],
               labels=[f"seed {k}" for k in seeds], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08),
               title="colour = seed (same colour = same network in every panel)", title_fontsize=7)
    ymax = axs[0].get_ylim()[1]
    for i, (b0, nm) in enumerate(zip(np.r_[0, bounds], phase_names)):
        axs[0].text(b0 + 5, ymax * 0.97, nm, fontsize=7, va="top", color=GREY)
    fig.tight_layout()
    save(fig, name)


# ------------------------------------------------------------------ transfer
TCONDS = ["cp_long_dense", "cp_long_sparse", "cp_stones_dense", "cp_stones_sparse", "stick_dense", "stick_sparse",
          "pendulum_dense", "acrobot_dense", "mountaincar_dense"]
TLAB = {"cp_long_dense": "CartPole long, dense", "cp_long_sparse": "CartPole long, sparse",
        "cp_stones_dense": "CartPole stones, dense", "cp_stones_sparse": "CartPole stones, sparse",
        "stick_dense": "Stick, dense", "stick_sparse": "Stick, sparse", "pendulum_dense": "Pendulum, dense",
        "acrobot_dense": "Acrobot, dense", "mountaincar_dense": "MountainCar, dense"}


def tr_curves(T, name, key="ret", ylab="training return"):
    fig, axs = plt.subplots(3, 4, figsize=(11, 7.5))
    axs = axs.flat
    src = [json.load(open(f)) for f in sorted(glob.glob(f"{T}/source/s*.json"))]
    ax = next(axs)
    for j in src:
        ax.plot(rmean([e["length"] for e in j["episodes_log"]], 50), color=ARMC["source"], lw=.7)
    ax.set_title("source: CartPole (phase 0)")
    ax.set_ylabel("episode length (50-ep running mean)")
    ax.set_xlabel("episode")
    for c in TCONDS + ["cartpole"]:
        ax = next(axs)
        for arm in (("cont",) if c == "cartpole" else TARMS):
            R = [json.load(open(f)) for f in sorted(glob.glob(f"{T}/{c}/{arm}/s*.json"))]
            if not R:
                continue
            Y = np.array([rmean([e[key] for e in j["episodes_log"]], 50) for j in R])
            m, s = Y.mean(0), Y.std(0)
            x = np.arange(1, len(m) + 1)
            ax.plot(x, m, color=ARMC[arm], lw=1, label=arm)
            ax.fill_between(x, m - s, m + s, color=ARMC[arm], alpha=.15, lw=0)
        ax.set_title(TLAB.get(c, "CartPole continued (cont)"))
        ax.set_xlabel("episode")
    for a in list(axs):
        a.axis("off")
    h = [plt.Line2D([], [], color=ARMC[a], label=a) for a in (*TARMS, "cont", "source")]
    fig.legend(handles=h, loc="upper center", ncol=9, bbox_to_anchor=(0.5, 1.02))
    fig.supylabel(f"{ylab} (50-ep running mean; line = mean of 5 seeds, band = ±1 sd)", fontsize=8)
    fig.tight_layout()
    save(fig, name)


def tr_metric_drift(T, name, metric, ylab):
    snaps = list(csv.DictReader(open(f"{T}/analysis/snapshots.csv")))
    fig, axs = plt.subplots(3, 3, figsize=(10, 7), sharex=True)
    cont = [r for r in snaps if r["arm"] == "cont"]
    for ax, c in zip(axs.flat, TCONDS):
        for arm, rows in [(a, [r for r in snaps if r["cond"] == c and r["arm"] == a]) for a in TARMS] + [("cont", cont)]:
            if not rows:
                continue
            eps = sorted({int(r["episode"]) for r in rows})
            v = [[float(r[metric]) for r in rows if int(r["episode"]) == e] for e in eps]
            m = np.array([np.mean(x) for x in v])
            s = np.array([np.std(x) for x in v])
            ax.plot(eps, m, color=ARMC[arm], lw=1, ls="--" if arm == "cont" else "-")
            ax.fill_between(eps, m - s, m + s, color=ARMC[arm], alpha=.12, lw=0)
        ax.set_title(TLAB[c])
        if metric.startswith("dist"):
            ax.set_yscale("symlog", linthresh=1e-4)
            ax.set_ylim(bottom=0)
    for a in axs[-1]:
        a.set_xlabel("episode")
    h = [plt.Line2D([], [], color=ARMC[a], ls="--" if a == "cont" else "-", label=a) for a in (*TARMS, "cont")]
    fig.legend(handles=h, loc="upper center", ncol=8, bbox_to_anchor=(0.5, 1.02))
    fig.supylabel(ylab + " (line = mean of 5 seeds, band = ±1 sd)", fontsize=8)
    fig.tight_layout()
    save(fig, name)


def tr_end_box(T, name):
    rows = list(csv.DictReader(open(f"{T}/analysis/runs.csv")))
    mets = [("dist_LA", "L/A block distance\nfrom source", True), ("corr_LA", "L/A weight correlation\nwith source", False),
            ("L_W", "L_W (bits)", False), ("frozen", "frozen-test return", False)]
    fig, axs = plt.subplots(len(mets), 1, figsize=(11, 9))
    arms = TARMS
    for ax, (m, lab, logy) in zip(axs, mets):
        for i, c in enumerate(TCONDS):
            for j, a in enumerate(arms):
                v = [float(r[m]) for r in rows if r["cond"] == c and r["arm"] == a]
                x = i + (j - (len(arms) - 1) / 2) * 0.11
                ax.plot(np.full(len(v), x), v, "o", color=ARMC[a], ms=3, mfc="none")
                if v:
                    ax.plot([x - .045, x + .045], [np.median(v)] * 2, color=ARMC[a], lw=1.5)
        cv = [float(r[m]) for r in rows if r["arm"] == "cont"]
        if cv and m != "frozen":
            ax.axhline(np.mean(cv), color=ARMC["cont"], ls="--", lw=.8)
        if logy:
            ax.set_yscale("symlog", linthresh=1e-5)
            ax.set_ylim(bottom=0)
        ax.set_xticks(range(len(TCONDS)))
        ax.set_xticklabels([TLAB[c].replace(", ", "\n") for c in TCONDS], fontsize=7)
        ax.set_ylabel(lab)
    h = [plt.Line2D([], [], color=ARMC[a], marker="o", mfc="none", ls="", label=a) for a in arms]
    h += [plt.Line2D([], [], color=ARMC["cont"], ls="--", label="cont mean"),
          plt.Line2D([], [], color="k", lw=1.5, label="median")]
    fig.legend(handles=h, loc="upper center", ncol=9, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    save(fig, name)


# ------------------------------------------------------------------ noCA schematic
def noca_schematic(name):
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.8))
    titles = ["original wiring", "no C→A, C→L at 0.6\n(map term prunes L→A)", "no C→A, C→L at 0.6\n(--exempt-la: L→A spared)"]
    for ax, t, mode in zip(axs, titles, ("std", "noCA", "exLA")):
        pos = {"C": (0, 0), "L1": (1.2, .6), "L2": (1.2, -.6), "A": (2.4, 0)}
        for k, (x, y) in pos.items():
            ax.add_patch(plt.Circle((x, y), .28, fc={"C": "#e8e6e1", "L1": "#cfe0f8", "L2": "#cfe0f8", "A": "#f8dccf"}[k],
                                    ec="#555", lw=1))
            ax.text(x, y, k, ha="center", va="center", fontsize=9)

        def arr(a, b, **kw):
            (x0, y0), (x1, y1) = pos[a], pos[b]
            d = np.hypot(x1 - x0, y1 - y0)
            ux, uy = (x1 - x0) / d, (y1 - y0) / d
            ax.annotate("", xy=(x1 - .3 * ux, y1 - .3 * uy), xytext=(x0 + .3 * ux, y0 + .3 * uy),
                        arrowprops=dict(arrowstyle="-|>", **kw))
        cl = dict(lw=2.2 if mode != "std" else 1.2, color="#222")
        arr("C", "L1", **cl)
        arr("C", "L2", **cl)
        if mode == "std":
            arr("C", "A", lw=1.2, color="#222")
        la = dict(lw=1.2, color="#3a9e5c" if mode == "exLA" else "#999", ls="--" if mode != "exLA" else "-")
        arr("L1", "A", **la)
        arr("L2", "A", **la)
        ax.set_title(t)
        ax.set_xlim(-.5, 2.9)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        ax.axis("off")
    h = [plt.Line2D([], [], color="#222", lw=1.2, label="routing link, p 0.3 (exempt from map term)"),
         plt.Line2D([], [], color="#222", lw=2.2, label="routing link, p 0.6 (exempt)"),
         plt.Line2D([], [], color="#999", ls="--", label="between-community link, p = p_cross (map term on)"),
         plt.Line2D([], [], color="#3a9e5c", label="between-community link, p = p_cross (exempt)")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    save(fig, name)


def wiring_compare(name):
    base = "initialisation_prelim_test/results/grid_shape20_start10-20"
    wir = [("original", base + "_jax"), ("no C→A", base + "_noCA_jax"), ("no C→A,\nL→A exempt", base + "_noCA_exLA_jax")]
    data = {w: [r for r in read_summary(G) if r["latents"] == "2"] for w, G in wir}
    mets = [("|pref| at the end\n(mean of L1, L2)", lambda r: (abs(float(r["pref_L1"])) + abs(float(r["pref_L2"]))) / 2),
            ("share of latent output\nto A at the end", lambda r: (float(r["toA_L1"]) + float(r["toA_L2"])) / 2),
            ("frozen time in band", lambda r: float(r["in_band"]))]
    fig, axs = plt.subplots(len(mets), 3, figsize=(11, 7))
    for j, task in enumerate(TASKS):
        for i, (lab, f) in enumerate(mets):
            ax = axs[i, j]
            x, ticks, tl = 0, [], []
            for w, _ in wir:
                for px in PXS:
                    for k, col in (("1", BLUE), ("3", ORANGE)):
                        v = [f(r) for r in data[w] if r["task"] == task and float(r["p_cross"]) == px and r["a_split"] == k]
                        ax.plot(np.full(len(v), x) + np.linspace(-.2, .2, len(v)), v, "o", color=col, ms=2.8, mfc="none")
                        x += 1
                    x += .4
                ticks.append(x - 4.2)
                tl.append(w)
                ax.axvline(x - .2, color=GREY, lw=.5)
                x += .6
            ax.set_xticks(ticks)
            ax.set_xticklabels(tl, fontsize=7)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(task)
    h = [plt.Line2D([], [], color=BLUE, marker="o", mfc="none", ls="", label="A one community"),
         plt.Line2D([], [], color=ORANGE, marker="o", mfc="none", ls="", label="A split")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.01, "within each wiring, three column pairs left to right: p_cross 0.5, 0.25, 0.005", ha="center",
             fontsize=7)
    fig.tight_layout()
    save(fig, name)


def pref_signs(name):
    base = "initialisation_prelim_test/results/grid_shape20_start10-20"
    wir = [("original", base + "_jax"), ("no C→A", base + "_noCA_jax"), ("no C→A, L→A exempt", base + "_noCA_exLA_jax")]
    cols = {0.5: "#1b9e77", 0.25: "#7570b3", 0.005: "#d95f02"}
    fig, axs = plt.subplots(3, 3, figsize=(9, 9))
    for i, (w, G) in enumerate(wir):
        rows = [r for r in read_summary(G) if r["latents"] == "2"]
        for j, task in enumerate(TASKS):
            ax = axs[i, j]
            for r in [r for r in rows if r["task"] == task]:
                ax.plot(float(r["pref_L1"]), float(r["pref_L2"]), "o" if r["a_split"] == "1" else "^",
                        color=cols[float(r["p_cross"])], ms=4, mfc="none")
            ax.axhline(0, color=GREY, lw=.5)
            ax.axvline(0, color=GREY, lw=.5)
            ax.set_xlim(-1.05, 1.05)
            ax.set_ylim(-1.05, 1.05)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(task)
            if j == 0:
                ax.set_ylabel(f"{w}\npref L2 (end)")
            if i == 2:
                ax.set_xlabel("pref L1 (end)")
    h = [plt.Line2D([], [], color=c, marker="s", ls="", label=f"p_cross {p:g}") for p, c in cols.items()]
    h += [plt.Line2D([], [], color="k", marker="o", mfc="none", ls="", label="A one community"),
          plt.Line2D([], [], color="k", marker="^", mfc="none", ls="", label="A split")]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    save(fig, name)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "transfer":
    T = "transfer_test/results_jax"
    tr_curves(T, "tr_curves")
    tr_curves(T, "tr_lengths", key="length", ylab="episode length")
    tr_metric_drift(T, "tr_drift", "dist_LA", "L/A block distance from source")
    tr_metric_drift(T, "tr_corr", "corr_LA", "L/A weight correlation with source")
    tr_metric_drift(T, "tr_LW", "L_W", "L_W (bits)")
    tr_end_box(T, "tr_end")
    print("ok transfer")
    sys.exit(0)

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "noca":
    for G, nm in (("initialisation_prelim_test/results/grid_shape20_start10-20_noCA_jax", "noca"),
                  ("initialisation_prelim_test/results/grid_shape20_start10-20_noCA_exLA_jax", "nocaex")):
        grid_curves(G, f"grid_{nm}_curves", {"noca": "no C→A", "nocaex": "no C→A, L→A exempt"}[nm], lats=("lat",))
        grid_inband(G, f"grid_{nm}_inband")
        grid_latents(G, f"grid_{nm}_latents")
    wiring_compare("grid_wiring_compare")
    pref_signs("grid_pref_signs")
    print("ok noca")
    sys.exit(0)

if __name__ == "__main__":
    S, U = "initialisation_prelim_test/results/grid_shape20_start10-20_jax", "initialisation_prelim_test/results/grid"
    grid_curves(S, "grid_shaped_curves", "shaped grid (c = 20, starts 10–20°)")
    grid_curves(U, "grid_unshaped_curves", "unshaped grid (starts 50–80°)")
    grid_structure(S, "grid_shaped_structure")
    grid_structure(U, "grid_unshaped_structure")
    grid_inband(S, "grid_shaped_inband")
    grid_latents(S, "grid_shaped_latents")
    grid_latents(U, "grid_unshaped_latents")
    seq("initialisation_prelim_test/results/dynamic", "seq_stick", ["R", "L", "mixed"],
        [("L_W", "L_W (bits)"), ("A_LR", "A_LR"), ("persist_A", "persist_A")])
    seq("experiments/results/wall_transfer/dynamic", "seq_wall", ["R", "L", "standard"],
        [("L_W", "L_W (bits)"), ("A_cross_half", "A cross-half share"), ("beta", "β")])
    T = "transfer_test/results_jax"
    tr_curves(T, "tr_curves")
    tr_curves(T, "tr_lengths", key="length", ylab="episode length")
    tr_metric_drift(T, "tr_drift", "dist_LA", "L/A block distance from source")
    tr_metric_drift(T, "tr_corr", "corr_LA", "L/A weight correlation with source")
    tr_metric_drift(T, "tr_LW", "L_W", "L_W (bits)")
    tr_end_box(T, "tr_end")
    noca_schematic("noca_schematic")
    print("ok")
