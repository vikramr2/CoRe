"""Same seed vs fresh seed in the transfer test: figures and LaTeX tables for docs/hypothesis_tests.
python figs/seed_compare.py FIGDIR TABLEDIR  (run from the repo root, after transfer_test.analysis)"""
import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu, wilcoxon  # noqa: E402

FIG, TAB = sys.argv[1], sys.argv[2]
T = "transfer_test/results_jax"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
CONDS = ["cp_long_dense", "cp_long_sparse", "cp_stones_dense", "cp_stones_sparse", "stick_dense", "stick_sparse",
         "pendulum_dense", "acrobot_dense", "mountaincar_dense"]
LAB = {"cp_long_dense": "CartPole long, dense", "cp_long_sparse": "CartPole long, sparse",
       "cp_stones_dense": "CartPole stones, dense", "cp_stones_sparse": "CartPole stones, sparse",
       "stick_dense": "Stick, dense", "stick_sparse": "Stick, sparse", "pendulum_dense": "Pendulum, dense",
       "acrobot_dense": "Acrobot, dense", "mountaincar_dense": "MountainCar, dense"}
ARMS = ("T", "Tst", "S", "S2")
ARMC = {"T": "#2a6fdb", "Tst": "#0b8a8a", "S": "#8a63c9", "S2": "#d6457f", "source": "#222222"}
ARML = {"T": "T (source W)", "Tst": "Tst (source structure,\nfresh weights)", "S": "S (same seed: source's initial W)",
        "S2": "S2 (fresh seed)"}
COMMS = ("C", "L1", "L2", "A1", "A2")


def load(p):
    z = np.load(p, allow_pickle=False)
    snaps = {int(k[4:]): z[k].astype(float) for k in z.files if k.startswith("W_ep")}
    return dict(sorted(snaps.items())), z["m"], z["mask"]


def block(W, m):
    H = np.eye(5)[m]
    return (H.T @ W @ H) / np.bincount(m, minlength=5)[None, :]


def within(mask, m):
    la = np.isin(m, [1, 2, 3, 4])
    return mask & (m[:, None] == m[None, :]) & la[:, None]


def rmean(x, w=50):
    c = np.cumsum(np.r_[0, np.asarray(x, float)])
    return np.array([(c[i + 1] - c[max(0, i + 1 - w)]) / (i + 1 - max(0, i + 1 - w)) for i in range(len(x))])


# ------------------------------------------------------------------ collect
src = {}
for s in range(5):
    snaps, m, mask = load(f"{T}/source/s{s}.npz")
    src[s] = dict(W0=snaps[0], W=snaps[max(snaps)], m=m, mask=mask, B0=block(snaps[0], m), B=block(snaps[max(snaps)], m))
rows, traj, blocks = [], [], {a: [] for a in ("S", "S2", "S2_0")}
runs_csv = {(r["cond"], r["arm"], int(r["seed"])): r for r in csv.DictReader(open(f"{T}/analysis/runs.csv"))}
for c in CONDS:
    for a in ARMS:
        for s in range(5):
            p = f"{T}/{c}/{a}/s{s}.npz"
            if not os.path.exists(p):
                continue
            snaps, m, mask = load(p)
            W0, W = snaps[0], snaps[max(snaps)]
            B, B0, Bs = block(W, m), block(W0, m), src[s]["B"]
            nrm = lambda X, Y: float(np.linalg.norm((X - Y)[1:, 1:]) / np.linalg.norm(Y[1:, 1:]))  # noqa: E731
            wi = within(mask, m)
            wis = within(mask & src[s]["mask"], m)
            r = dict(cond=c, arm=a, seed=s, d_src=nrm(B, Bs), d_own=nrm(B, B0), d_start_src=nrm(B0, Bs),
                     c_own=float(np.corrcoef(W[wi], W0[wi])[0, 1]),
                     c_src=float(np.corrcoef(W[wis], src[s]["W"][wis])[0, 1]),
                     c_start_src=float(np.corrcoef(W0[wis], src[s]["W"][wis])[0, 1]),
                     mask_overlap=float((mask & src[s]["mask"]).sum() / mask.sum()))
            rr = runs_csv.get((c, a, s), {})
            for k in ("auc", "final", "frozen", "L_W", "A1A2", "nmi_ref", "pref_kept"):
                if k in rr:
                    r[k] = float(rr[k])
            rows.append(r)
            if a in ("S", "S2"):
                traj.append(dict(cond=c, arm=a, seed=s, ep=list(snaps),
                                 d_src=[nrm(block(X, m), Bs) for X in snaps.values()],
                                 d_own=[nrm(block(X, m), B0) for X in snaps.values()]))
                blocks[a].append(B)
                if a == "S2":
                    blocks["S2_0"].append(B0)
# S2 end vs S end, same condition and seed index
for c in CONDS:
    for s in range(5):
        pa, pb = f"{T}/{c}/S/s{s}.npz", f"{T}/{c}/S2/s{s}.npz"
        if os.path.exists(pa) and os.path.exists(pb):
            (sa, m, _), (sb, _, _) = load(pa), load(pb)
            Ba, Bb = block(sa[max(sa)], m), block(sb[max(sb)], m)
            for r in rows:
                if r["cond"] == c and r["seed"] == s and r["arm"] == "S2":
                    r["d_S"] = float(np.linalg.norm((Bb - Ba)[1:, 1:]) / np.linalg.norm(Ba[1:, 1:]))


def sel(**kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


# ------------------------------------------------------------------ figure 1: block tables
def heat(ax, M, title, cmap="viridis", lim=None):
    im = ax.imshow(M, cmap=cmap, vmin=-lim if lim else None, vmax=lim)
    ax.set_xticks(range(5))
    ax.set_xticklabels(COMMS)
    ax.set_yticks(range(5))
    ax.set_yticklabels(COMMS)
    ax.set_title(title, fontsize=8)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]:.3f}" if abs(M[i, j]) >= 1e-3 or M[i, j] == 0 else f"{M[i, j]:.0e}",
                    ha="center", va="center", fontsize=5.5, color="w" if cmap == "viridis" and M[i, j] < .5 else "k")
    return im


mB0 = np.mean([src[s]["B0"] for s in src], 0)
mBs = np.mean([src[s]["B"] for s in src], 0)
mS = np.mean(blocks["S"], 0)
mS2 = np.mean(blocks["S2"], 0)
mS20 = np.mean(blocks["S2_0"], 0)
fig, axs = plt.subplots(2, 4, figsize=(12, 6.4))
heat(axs[0, 0], mB0, "S start = source episode 0")
heat(axs[0, 1], mBs, "source, episode 1500")
heat(axs[0, 2], mS, "S end (episode 1000)")
heat(axs[0, 3], mS2, "S2 end (episode 1000)")
heat(axs[1, 0], mS20, "S2 start (fresh seed, episode 0)")
lim = max(abs(mS - mBs).max(), abs(mS2 - mBs).max(), abs(mS2 - mS).max(), 1e-6)
heat(axs[1, 1], mS - mBs, "S end − source", "RdBu_r", lim)
heat(axs[1, 2], mS2 - mBs, "S2 end − source", "RdBu_r", lim)
im = heat(axs[1, 3], mS2 - mS, "S2 end − S end", "RdBu_r", lim)
fig.colorbar(im, ax=axs[1, :], fraction=0.015, label="difference")
for ax in axs.flat:
    ax.set_xlabel("from", fontsize=7)
    ax.set_ylabel("to", fontsize=7)
fig.savefig(f"{FIG}/seed_blocks.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ figure 2: trajectories
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, k, lab in ((axs[0], "d_src", "block distance from the source (episode 1500)"),
                   (axs[1], "d_own", "block distance from the run's own episode 0")):
    for a in ("S", "S2"):
        tr = [t for t in traj if t["arm"] == a]
        ep = tr[0]["ep"]
        Y = np.array([t[k] for t in tr])
        for y in Y:
            ax.plot(ep, y, color=ARMC[a], lw=.4, alpha=.25)
        ax.plot(ep, Y.mean(0), color=ARMC[a], lw=2, label=ARML[a])
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("episode")
    ax.set_ylabel(lab, fontsize=7)
axs[0].legend(fontsize=7)
fig.text(0.5, -0.04, "thin lines: one run (9 conditions × 5 seeds); thick: mean", ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(f"{FIG}/seed_traj.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ figure 3: end-of-run per condition
mets = [("d_src", "block distance\nfrom source", True), ("d_own", "block distance\nfrom own start", True),
        ("c_src", "within-community weight\ncorr. with source", False),
        ("c_own", "within-community weight\ncorr. with own start", False), ("L_W", "L_W (bits)", False),
        ("auc", "mean training\nreturn", False), ("frozen", "frozen-test\nreturn", False)]
fig, axs = plt.subplots(len(mets), 1, figsize=(11, 13))
for ax, (k, lab, logy) in zip(axs, mets):
    for i, c in enumerate(CONDS):
        for j, a in enumerate(ARMS):
            v = [r[k] for r in sel(cond=c, arm=a) if k in r]
            x = i + (j - 1.5) * 0.18
            ax.plot(np.full(len(v), x), v, "o", color=ARMC[a], ms=3, mfc="none")
            if v:
                ax.plot([x - .07, x + .07], [np.median(v)] * 2, color=ARMC[a], lw=1.5)
    if logy:
        ax.set_yscale("symlog", linthresh=1e-5)
        ax.set_ylim(bottom=0)
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels([LAB[c].replace(", ", "\n") for c in CONDS], fontsize=7)
    ax.set_ylabel(lab, fontsize=7)
h = [plt.Line2D([], [], color=ARMC[a], marker="o", mfc="none", ls="", label=ARML[a].replace("\n", " ")) for a in ARMS]
h.append(plt.Line2D([], [], color="k", lw=1.5, label="median"))
fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, .98))
fig.savefig(f"{FIG}/seed_end.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ figure 4: learning curves
fig, axs = plt.subplots(3, 3, figsize=(11, 8))
for ax, c in zip(axs.flat, CONDS):
    for a in ARMS:
        R = [json.load(open(f)) for f in sorted(glob.glob(f"{T}/{c}/{a}/s*.json"))]
        Y = np.array([rmean([e["ret"] for e in j["episodes_log"]]) for j in R])
        x = np.arange(1, Y.shape[1] + 1)
        ax.plot(x, Y.mean(0), color=ARMC[a], lw=1, label=ARML[a].replace("\n", " "))
        ax.fill_between(x, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0), color=ARMC[a], alpha=.12, lw=0)
    ax.set_title(LAB[c])
    ax.set_xlabel("episode")
h = [plt.Line2D([], [], color=ARMC[a], label=ARML[a].replace("\n", " ")) for a in ARMS]
fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
fig.supylabel("training return (50-ep running mean; line = mean of 5 seeds, band = ±1 sd)", fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIG}/seed_curves.pdf", bbox_inches="tight")
plt.close(fig)


# ------------------------------------------------------------------ tables
def ms(v, f="{:.3g}"):
    return (f.format(np.mean(v)) + r" $\pm$ " + f.format(np.std(v))) if len(v) else "--"


def pmw(a, b):
    return float(mannwhitneyu(a, b).pvalue) if len(a) > 1 and len(b) > 1 and len(set(a) | set(b)) > 1 else float("nan")


def pw(a, b):
    d = np.array(b) - np.array(a)
    return float(wilcoxon(a, b).pvalue) if len(d) > 1 and not np.allclose(d, 0) else float("nan")


def fp(p):
    return "--" if p != p else (f"{p:.2g}" if p >= 1e-3 else f"{p:.0e}")


K = [("d_src", "dist src"), ("d_own", "dist own start"), ("c_src", "corr src"), ("c_own", "corr own start"),
     ("L_W", r"$L_W$"), ("auc", "auc"), ("final", "final"), ("frozen", "frozen")]
out = [r"\paragraph*{Same seed (S) vs.\ fresh seed (S2), per condition.} Mean $\pm$ sd over 5 seeds at episode 1000;"
       r" $p$: two-sided Mann--Whitney S vs.\ S2. dist src / own start: $L/A$ block-table distance from the source"
       r" (episode 1500) / from the run's own episode 0. corr src / own start: correlation of the $L/A$"
       r" within-community synapse weights with the source / with the run's own episode 0 (S2 vs.\ source: on the"
       r" synapses both networks have). auc, final: mean training return over all / the last 100 episodes; frozen:"
       r" frozen-test return.", r"{\tiny\setlength{\tabcolsep}{2pt}", r"\begin{longtable}{ll" + "l" * len(K) + "}",
       r"\toprule", "condition & arm & " + " & ".join(lab for _, lab in K) + r" \\", r"\midrule", r"\endhead"]
for c in CONDS:
    for a in ("S", "S2"):
        out.append(f"{LAB[c]} & {a} & " + " & ".join(ms([r[k] for r in sel(cond=c, arm=a) if k in r]) for k, _ in K)
                   + r" \\")
    out.append(r" & $p$ & " + " & ".join(fp(pmw([r[k] for r in sel(cond=c, arm='S') if k in r],
                                                [r[k] for r in sel(cond=c, arm='S2') if k in r])) for k, _ in K)
               + r" \\ \addlinespace")
out += [r"\bottomrule", r"\end{longtable}}", ""]
# pooled
out += [r"\paragraph*{Pooled over the 9 conditions (45 runs per arm).} $p$: Mann--Whitney vs.\ S2; T and Tst for"
        r" reference.", r"{\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{l" + "l" * len(K) + "}",
        r"\toprule", "arm & " + " & ".join(lab for _, lab in K) + r" \\", r"\midrule", r"\endhead"]
for a in ARMS:
    out.append(f"{a} & " + " & ".join(ms([r[k] for r in sel(arm=a) if k in r]) for k, _ in K) + r" \\")
    if a != "S2":
        out.append(r"\quad $p$ vs.\ S2 & " + " & ".join(
            fp(pmw([r[k] for r in sel(arm=a) if k in r], [r[k] for r in sel(arm="S2") if k in r])) for k, _ in K)
            + r" \\")
out += [r"\bottomrule", r"\end{longtable}}", ""]
# start-state and S2 vs S
st = [(r"S, S2: block distance start $\to$ source end", lambda a: [r["d_start_src"] for r in sel(arm=a)]),
      (r"S, S2: within-community corr.\ start vs.\ source end", lambda a: [r["c_start_src"] for r in sel(arm=a)]),
      (r"S, S2: share of the run's synapses the source also has", lambda a: [r["mask_overlap"] for r in sel(arm=a)])]
out += [r"\paragraph*{Starting points.} Mean $\pm$ sd over the 45 runs per arm.\par\smallskip",
        r"\noindent{\footnotesize", r"\begin{tabular}{p{0.55\linewidth}ll}", r"\toprule", r"measure & S (same seed) & S2 (fresh seed) \\", r"\midrule"]
for lab, f in st:
    out.append(f"{lab} & {ms(f('S'))} & {ms(f('S2'))} \\\\")
dS = [r["d_S"] for r in sel(arm="S2") if "d_S" in r]
out.append(r"S2 end vs.\ S end: block distance (same condition and seed index) & -- & " + ms(dS) + r" \\")
out += [r"\bottomrule", r"\end{tabular}}\par", ""]
# mean block tables
out += [r"\paragraph*{Mean block tables.} $B[\text{to},\text{from}]$ = mean over the \emph{from} community's neurons of"
        r" the outgoing weight they send to the \emph{to} community; mean over 5 seeds (source) or 45 runs (S, S2).",
        r"{\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{ll" + "l" * 5 + "}", r"\toprule",
        r"network & to $\backslash$ from & " + " & ".join(COMMS) + r" \\", r"\midrule", r"\endhead"]
for nm, M in (("source, ep 0 (= S start)", mB0), ("source, ep 1500", mBs), ("S end", mS), ("S2 start", mS20),
              ("S2 end", mS2)):
    for i, c in enumerate(COMMS):
        out.append((nm if i == 0 else "") + f" & {c} & " + " & ".join(f"{M[i, j]:.4f}" for j in range(5)) + r" \\")
    out.append(r"\addlinespace")
out += [r"\bottomrule", r"\end{longtable}}"]
open(f"{TAB}/seed_compare.tex", "w").write("\n".join(out))
print("ok", len(rows))
