"""Transfer test: analysis of run.py's outputs (README.md). Run from the repo root:
  python -m transfer_test.analysis [--results DIR] [--louvain-seeds 10]
    DIR: the results folder (default transfer_test/results; the JAX runs: transfer_test/results_jax); outputs go to
    DIR/analysis
    -> results/analysis/snapshots.csv  one row per (condition, arm, seed, snapshot): the structure metrics below
       results/analysis/runs.csv       one row per run: performance and the end-of-run structure metrics
       results/analysis/summary.md     per condition x arm, mean +- sd over seeds at the end of training, the source
                                       networks, the tests, and the latent -> action table
       results/analysis/drift.png      L/A block distance from the source network vs episode, per condition and arm
       results/analysis/boxplots.png   end-of-run block distance, NMI vs the source partition, and training return
       results/analysis/blocks.png     the source networks' mean L/A block table and its change under each arm

Communities: C, L1, L2, A1, A2 (A1 = action 0, A2 = action 1). The L/A part is the 64 latent and action neurons; the
hypothesis is about it (the controller is free to rewire). Reference network: the source's final W (CartPole, 1500
episodes). For S the reference is still the source network (does the new task, from scratch, build the same
structure?); dist_init measures each run against its own episode-0 network (the source for the transfer arms).

Metrics per snapshot W:
  B[b, a]          mean over a's neurons of the weight they send to community b (columns of W sum to about 1, so B is
                   an outgoing-weight share table); B_LA its 4 x 4 L/A part
  dist_LA          ||B_LA - B_LA(ref)||_F / ||B_LA(ref)||_F; dist_all the same on the 5 x 5 table; dist_init_LA
                   against the run's own episode-0 network
  corr_LA          Pearson correlation of the L/A -> L/A synapse weights (the mask's entries) with the reference
  corr_within      the same within each of L1, L2, A1, A2, averaged
  nmi_intended     NMI between Louvain communities of the L/A subgraph (W + W^T, best modularity of n seeds) and the
                   intended L1, L2, A1, A2; nmi_ref the NMI with the reference network's Louvain communities; n_comm the
                   number of communities found
  within_<c>       B[c, c] (the share a community keeps inside itself); A1A2 = B[A1, A2] + B[A2, A1]
  <L>-><A>         B[A, L] for L in L1, L2 and A in A1, A2; pref_<L> = (B[A2, L] - B[A1, L]) / (B[A1, L] + B[A2, L]),
                   pref_kept the fraction of latents whose preference has the reference's sign
  L_W              map equation of W's own walk (uniform teleportation) under C, L1, L2, A1, A2
Performance per run: auc = the mean training return over all episodes, final = the mean over the last 100, frozen =
the mean return of the 50 frozen-test episodes, success / fell / length means of the frozen test.
Tests (n = 5 seeds; the smallest two-sided p of a paired Wilcoxon with 5 pairs is 0.0625): T vs Toff and T vs sealed
paired by seed (same source network), T vs S Mann-Whitney, and the transfer arms' dist_LA vs cont's (Mann-Whitney)."""
import argparse
import csv
import json
import math
import pathlib
import re

import matplotlib
import networkx as nx
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

from experiments.structure import walk_L

from . import envs as E
from .run import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = RESULTS / "analysis"
COMMS = ("C", "L1", "L2", "A1", "A2")
LA = (1, 2, 3, 4)
ARMS = ("T", "Toff", "sealed", "S", "Tst", "Tstoff", "S2")
ARM_COLOR = {"T": "#2a6fdb", "Toff": "#e07b39", "sealed": "#3a9e5c", "S": "#8a63c9", "cont": "#888888",
             "Tst": "#0b8a8a", "Tstoff": "#c9a227", "S2": "#d6457f"}
COND_LABEL = {"cp_long_dense": "CartPole long, dense", "cp_long_sparse": "CartPole long, sparse",
              "cp_stones_dense": "CartPole stones, dense", "cp_stones_sparse": "CartPole stones, sparse",
              "stick_dense": "Stick, dense", "stick_sparse": "Stick, sparse", "pendulum_dense": "Pendulum, dense",
              "acrobot_dense": "Acrobot, dense", "mountaincar_dense": "MountainCar, dense"}


def load(path):
    z = np.load(path, allow_pickle=False)
    snaps = {int(re.fullmatch(r"W_ep(\d+)", k)[1]): z[k].astype(float) for k in z.files if k.startswith("W_ep")}
    return dict(sorted(snaps.items())), z["m"], z["mask"]


def block(W, m):
    H = np.eye(len(COMMS))[m]
    return (H.T @ W @ H) / np.bincount(m, minlength=len(COMMS))[None, :]


def louvain(W, m, seeds):
    """Best-modularity Louvain partition of the L/A subgraph (symmetrised); labels over the L/A neurons."""
    idx = np.flatnonzero(np.isin(m, LA))
    S = W[np.ix_(idx, idx)]
    G = nx.from_numpy_array(S + S.T)
    best, bq = None, -np.inf
    for s in range(seeds):
        P = nx.community.louvain_communities(G, weight="weight", seed=s)
        q = nx.community.modularity(G, P, weight="weight")
        if q > bq:
            best, bq = P, q
    lab = np.empty(len(idx), int)
    for k, c in enumerate(best):
        lab[list(c)] = k
    return lab


def nmi(a, b):
    """Normalised mutual information (arithmetic-mean normalisation), natural log."""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    P = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(P, (a, b), 1)
    P /= P.sum()
    pa, pb = P.sum(1), P.sum(0)
    nz = P > 0
    mi = (P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz])).sum()
    h = -(pa * np.log(pa)).sum() - (pb * np.log(pb)).sum()
    return float(2 * mi / h) if h > 0 else 1.0


def la_entries(mask, m):
    la = np.isin(m, LA)
    return mask & la[:, None] & la[None, :]


def pref(B, li):
    return (B[4, li] - B[3, li]) / max(B[3, li] + B[4, li], 1e-300)


def metrics(W, ref, m, mask, seeds, run_mask=None):
    """ref: dict(B, W, lab) of the reference network. run_mask: the run's own synapse mask when it differs from the
    reference's (S2: another seed); synapse-level correlations then use the synapses both have."""
    B = block(W, m)
    if run_mask is not None:
        mask = mask & run_mask
    sel = la_entries(mask, m)
    lab = louvain(W, m, seeds)
    out = dict(dist_LA=float(np.linalg.norm(B[1:, 1:] - ref["B"][1:, 1:]) / np.linalg.norm(ref["B"][1:, 1:])),
               dist_all=float(np.linalg.norm(B - ref["B"]) / np.linalg.norm(ref["B"])),
               corr_LA=float(np.corrcoef(W[sel], ref["W"][sel])[0, 1]),
               nmi_intended=nmi(lab, m[np.isin(m, LA)]), nmi_ref=nmi(lab, ref["lab"]), n_comm=int(lab.max() + 1),
               L_W=walk_L(W, m, len(COMMS)), A1A2=float(B[3, 4] + B[4, 3]))
    cw = []
    for c in LA:
        s = mask & (m == c)[:, None] & (m == c)[None, :]
        cw.append(np.corrcoef(W[s], ref["W"][s])[0, 1])
        out[f"within_{COMMS[c]}"] = float(B[c, c])
    out["corr_within"] = float(np.mean(cw))
    kept = []
    for li in (1, 2):
        for ai in (3, 4):
            out[f"{COMMS[li]}->{COMMS[ai]}"] = float(B[ai, li])
        out[f"pref_{COMMS[li]}"] = float(pref(B, li))
        kept.append(np.sign(pref(B, li)) == np.sign(pref(ref["B"], li)))
    out["pref_kept"] = float(np.mean(kept))
    return out


def reference(seed, seeds):
    snaps, m, mask = load(RESULTS / "source" / f"s{seed}.npz")
    W = snaps[max(snaps)]
    return dict(W=W, B=block(W, m), lab=louvain(W, m, seeds)), m, mask


def runs():
    """(cond, arm, seed, json path) of every finished transfer run."""
    for p in sorted(RESULTS.glob("*/*/s*.json")):
        cond, arm = p.parent.parent.name, p.parent.name
        if cond in (*E.CONDS, "cartpole") and arm in (*ARMS, "cont"):
            yield cond, arm, int(p.stem[1:]), p


def perf(res):
    log = res["episodes_log"]
    r = np.array([e["ret"] for e in log])
    fz = res["frozen"]
    return dict(auc=float(r.mean()), final=float(r[-100:].mean()), frozen=float(np.mean([e["ret"] for e in fz])),
                frozen_length=float(np.mean([e["length"] for e in fz])),
                frozen_success=float(np.mean([e["success"] for e in fz])),
                frozen_fell=float(np.mean([e["fell"] for e in fz])))


def collect(seeds):
    refs, snap_rows, run_rows = {}, [], []
    for p in sorted((RESULTS / "source").glob("s*.npz")):
        s = int(p.stem[1:])
        refs[s] = reference(s, seeds)
        res = json.loads(p.with_suffix(".json").read_text())
        snaps, m, mask = load(p)
        for ep, W in snaps.items():
            snap_rows.append(dict(cond="source", arm="source", seed=s, episode=ep,
                                  **metrics(W, refs[s][0], m, mask, seeds)))
        run_rows.append(dict(cond="source", arm="source", seed=s, **perf(res),
                             **{k: v for k, v in snap_rows[-1].items() if k not in ("cond", "arm", "seed")}))
    for cond, arm, s, p in runs():
        if s not in refs:
            continue
        ref, m, mask = refs[s]
        snaps, _, rmask = load(p.with_suffix(".npz"))
        own = block(snaps[0], m)
        for ep, W in snaps.items():
            row = dict(cond=cond, arm=arm, seed=s, episode=ep, **metrics(W, ref, m, mask, seeds, rmask))
            row["dist_init_LA"] = float(np.linalg.norm(block(W, m)[1:, 1:] - own[1:, 1:]) / np.linalg.norm(own[1:, 1:]))
            snap_rows.append(row)
        run_rows.append(dict(cond=cond, arm=arm, seed=s, **perf(json.loads(p.read_text())),
                             **{k: v for k, v in snap_rows[-1].items() if k not in ("cond", "arm", "seed")}))
    return refs, snap_rows, run_rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def fmt(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.3g}")


def ms(v):
    return f"{np.mean(v):.3g} ± {np.std(v):.2g}" if len(v) else "–"


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def p_paired(a, b):
    """Two-sided Wilcoxon over seeds present in both; nan if fewer than 2 pairs or all differences 0."""
    common = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in common])
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan")
    return float(wilcoxon([a[s] for s in common], [b[s] for s in common]).pvalue)


def p_mw(a, b):
    a, b = list(a), list(b)
    return float(mannwhitneyu(a, b).pvalue) if len(a) > 1 and len(b) > 1 else float("nan")


END_KEYS = ("dist_LA", "dist_init_LA", "nmi_ref", "nmi_intended", "corr_LA", "corr_within", "A1A2", "pref_kept", "L_W")
PERF_KEYS = ("auc", "final", "frozen", "frozen_length", "frozen_success")


def summary(run_rows):
    L = ["# Transfer test: summary", "",
         "End of training (episode 1000; source networks at episode 1500). Mean ± sd over seeds. Structure metrics are "
         "against each seed's source network (module doc of `transfer_test/analysis.py`).", ""]
    src = sel(run_rows, cond="source")
    L += [f"**Source networks (CartPole, n = {len(src)}):** training return (last 100) "
          f"{ms([r['final'] for r in src])}, frozen return {ms([r['frozen'] for r in src])}, "
          "NMI(Louvain, intended L1 L2 A1 A2) "
          f"{ms([r['nmi_intended'] for r in src])}, L_W {ms([r['L_W'] for r in src])}.", ""]
    cont = sel(run_rows, cond="cartpole", arm="cont")
    conds = [c for c in E.CONDS if sel(run_rows, cond=c)]
    for title, keys in (("Structure (L/A part)", END_KEYS), ("Performance", PERF_KEYS)):
        L += [f"## {title}", "", "| condition | arm | n | " + " | ".join(keys) + " |",
              "|---|---|---|" + "---|" * len(keys)]
        for c in conds + (["cartpole"] if cont else []):
            for arm in (ARMS if c != "cartpole" else ("cont",)):
                rr = sel(run_rows, cond=c, arm=arm)
                if rr:
                    L.append(f"| {COND_LABEL.get(c, 'CartPole (continued)')} | {arm} | {len(rr)} | "
                             + " | ".join(ms([r[k] for r in rr if k in r]) for k in keys) + " |")
        L.append("")
    L += ["## Tests", "", "Two-sided p. Paired Wilcoxon by seed for T vs Toff and T vs sealed (minimum 0.0625 at n = "
          "5); Mann-Whitney for T vs S and for each arm's dist_LA vs cont's.", "",
          "| condition | metric | T vs Toff | T vs sealed | T vs S | T vs cont | Toff vs cont |",
          "|---|---|---|---|---|---|---|"]
    cd = [r["dist_LA"] for r in cont]
    for c in conds:
        by = {a: {r["seed"]: r for r in sel(run_rows, cond=c, arm=a)} for a in ARMS}
        for k in ("dist_LA", "nmi_ref", "corr_LA", "auc", "frozen"):
            g = {a: {s: r[k] for s, r in by[a].items()} for a in ARMS}
            vs_cont = [fmt(p_mw(g[a].values(), cd)) if k == "dist_LA" else "" for a in ("T", "Toff")]
            L.append(f"| {COND_LABEL[c]} | {k} | {fmt(p_paired(g['T'], g['Toff']))} | "
                     f"{fmt(p_paired(g['T'], g['sealed']))} | {fmt(p_mw(g['T'].values(), g['S'].values()))} | "
                     f"{vs_cont[0]} | {vs_cont[1]} |")
    L += ["", "Structure-only and other-seed arms (Tst, Tstoff: the source's surviving synapses with fresh weights; S2: "
          "from scratch on another seed). Paired Wilcoxon by seed for Tst vs T and Tst vs Tstoff (same source); "
          "Mann-Whitney otherwise.", "",
          "| condition | metric | Tst vs T | Tst vs Tstoff | Tst vs S | Tst vs S2 | S2 vs S |", "|---|---|---|---|---|---|---|"]
    for c in conds:
        by = {a: {r["seed"]: r for r in sel(run_rows, cond=c, arm=a)} for a in ARMS}
        if not by["Tst"] and not by["S2"]:
            continue
        for k in ("dist_LA", "nmi_ref", "corr_LA", "auc", "frozen"):
            g = {a: {s: r[k] for s, r in by[a].items()} for a in ARMS}
            L.append(f"| {COND_LABEL[c]} | {k} | {fmt(p_paired(g['Tst'], g['T']))} | "
                     f"{fmt(p_paired(g['Tst'], g['Tstoff']))} | {fmt(p_mw(g['Tst'].values(), g['S'].values()))} | "
                     f"{fmt(p_mw(g['Tst'].values(), g['S2'].values()))} | "
                     f"{fmt(p_mw(g['S2'].values(), g['S'].values()))} |")
    L += ["", "## Latent → action weights (B[A, L], end of training)", "",
          "| condition | arm | L1→A1 | L1→A2 | L2→A1 | L2→A2 | pref kept |", "|---|---|---|---|---|---|---|"]
    for c in ["source"] + conds:
        for arm in (("source",) if c == "source" else ARMS):
            rr = sel(run_rows, cond=c, arm=arm)
            if rr:
                L.append(f"| {COND_LABEL.get(c, 'source (CartPole)')} | {arm} | "
                         + " | ".join(ms([r[k] for r in rr]) for k in ("L1->A1", "L1->A2", "L2->A1", "L2->A2",
                                                                       "pref_kept")) + " |")
    return "\n".join(L) + "\n"


def drift_fig(snap_rows, path):
    conds = [c for c in E.CONDS if sel(snap_rows, cond=c)]
    if not conds:
        return
    nc = 3
    nr = math.ceil(len(conds) / nc)
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.2 * nr), squeeze=False, sharey=True)
    cont = sel(snap_rows, cond="cartpole", arm="cont")
    for ax, c in zip(axs.flat, conds):
        for arm, rows in [(a, sel(snap_rows, cond=c, arm=a)) for a in ARMS] + [("cont", cont)]:
            if not rows:
                continue
            eps = sorted({r["episode"] for r in rows})
            y = np.array([[r["dist_LA"] for r in rows if r["episode"] == e] for e in eps], dtype=object)
            mu = np.array([np.mean(v) for v in y])
            sd = np.array([np.std(v) for v in y])
            ax.plot(eps, mu, color=ARM_COLOR[arm], lw=2 if arm != "cont" else 1.5,
                    ls="--" if arm == "cont" else "-", label=arm)
            ax.fill_between(eps, mu - sd, mu + sd, color=ARM_COLOR[arm], alpha=0.15, lw=0)
        ax.set_title(COND_LABEL[c], fontsize=10)
        ax.set_xlabel("episode")
        ax.grid(alpha=0.3)
    for ax in axs[:, 0]:
        ax.set_ylabel("L/A block distance from source")
    for ax in list(axs.flat)[len(conds):]:
        ax.axis("off")
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def box_fig(run_rows, path):
    conds = [c for c in E.CONDS if sel(run_rows, cond=c)]
    if not conds:
        return
    keys = (("dist_LA", "L/A block distance from source"), ("nmi_ref", "NMI vs source communities"),
            ("auc", "mean training return\n(scaled per condition:\n0 worst run, 1 best)"))
    fig, axs = plt.subplots(len(keys), 1, figsize=(max(8, 1.6 * len(conds)), 3.0 * len(keys)), squeeze=False)
    w = 0.8 / len(ARMS)
    cont = sel(run_rows, cond="cartpole", arm="cont")
    for ax, (k, lab) in zip(axs[:, 0], keys):
        for i, c in enumerate(conds):
            allv = [r[k] for r in sel(run_rows, cond=c) if r["arm"] in ARMS]
            lo, hi = min(allv), max(allv)
            for j, arm in enumerate(ARMS):
                v = [r[k] for r in sel(run_rows, cond=c, arm=arm)]
                if k == "auc":
                    v = [(x - lo) / (hi - lo) if hi > lo else 0.5 for x in v]
                if v:
                    b = ax.boxplot([v], positions=[i + (j - (len(ARMS) - 1) / 2) * w], widths=w * 0.85,
                                   patch_artist=True,
                                   showfliers=False)
                    b["boxes"][0].set(facecolor=ARM_COLOR[arm], alpha=0.6)
                    b["medians"][0].set(color="k")
                    ax.plot(np.full(len(v), i + (j - (len(ARMS) - 1) / 2) * w), v, ".", color="k", ms=3)
        if k != "auc" and cont:
            ax.axhline(np.mean([r[k] for r in cont]), color=ARM_COLOR["cont"], ls="--", lw=1)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([COND_LABEL[c].replace(", ", "\n") for c in conds], fontsize=8)
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ARM_COLOR[a], alpha=0.6) for a in ARMS]
    handles.append(plt.Line2D([0], [0], color=ARM_COLOR["cont"], ls="--"))
    axs[0, 0].legend(handles, [*ARMS, "cont (CartPole continued)"], fontsize=8, frameon=False, ncol=5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def blocks_fig(refs, path, run_rows):
    """Mean source L/A block table, and the mean end-of-run change per arm (averaged over conditions)."""
    if not refs:
        return
    B0 = np.mean([r[0]["B"][1:, 1:] for r in refs.values()], 0)
    arms = [a for a in (*ARMS, "cont") if sel(run_rows, arm=a)]
    fig, axs = plt.subplots(1, 1 + len(arms), figsize=(3.1 * (1 + len(arms)), 3.0))
    axs = np.atleast_1d(axs)
    names = COMMS[1:]
    im = axs[0].imshow(B0, cmap="viridis")
    axs[0].set_title("source B[to, from]", fontsize=9)
    fig.colorbar(im, ax=axs[0], fraction=0.046)
    lim, deltas = 1e-9, {}
    for a in arms:
        D = []
        for r in sel(run_rows, arm=a):
            snaps, m, _ = load(RESULTS / r["cond"] / a / f"s{r['seed']}.npz")
            D.append(block(snaps[max(snaps)], m)[1:, 1:] - refs[r["seed"]][0]["B"][1:, 1:])
        deltas[a] = np.mean(D, 0)
        lim = max(lim, np.abs(deltas[a]).max())
    for ax, a in zip(axs[1:], arms):
        im = ax.imshow(deltas[a], cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"{a}: end − source", fontsize=9)
    fig.colorbar(im, ax=axs[-1], fraction=0.046)
    for ax in axs:
        ax.set_xticks(range(4))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_yticks(range(4))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("from", fontsize=8)
    axs[0].set_ylabel("to", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    global RESULTS, OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=None, help="results folder (default transfer_test/results)")
    ap.add_argument("--louvain-seeds", type=int, default=10)
    a = ap.parse_args()
    if a.results:
        RESULTS = pathlib.Path(a.results).resolve()
        OUT = RESULTS / "analysis"
    OUT.mkdir(parents=True, exist_ok=True)
    refs, snap_rows, run_rows = collect(a.louvain_seeds)
    write_csv(OUT / "snapshots.csv", snap_rows)
    write_csv(OUT / "runs.csv", run_rows)
    (OUT / "summary.md").write_text(summary(run_rows))
    drift_fig(snap_rows, OUT / "drift.png")
    box_fig(run_rows, OUT / "boxplots.png")
    blocks_fig(refs, OUT / "blocks.png", run_rows)
    print(f"{len(refs)} source networks, {len(run_rows) - len(refs)} transfer runs -> {OUT}")


if __name__ == "__main__":
    main()
