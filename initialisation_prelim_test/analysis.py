"""Initialisation prelim test: analysis of run.py's outputs. Run from the repo root:
  python -m initialisation_prelim_test.analysis [DIR] [--states 200]   (DIR default: results/dynamic)
    -> DIR/analysis/snapshots.csv  every snapshot of every seed, the metrics below
       DIR/analysis/summary.md     training returns per phase; metrics at each phase end (mean +- sd over seeds) and
                                   their change between phase ends (paired Wilcoxon); the frozen tests
       DIR/analysis/eval.csv       one row per (seed, network, condition)
       DIR/analysis/structure.svg  node-link figure of the seven groups at each phase end and the changes between ends
Groups (nodes): the controller's theta < 0 / theta > 0 halves (C-, C+), L1, L2, and the action community's none block,
its three L blocks (A-L) and its three R blocks (A-R). The communities of the walk are C, L1, L2, A.
Metrics per snapshot: L_W (map equation of W's own walk, uniform teleportation), basic.block_shares, persist_<c>,
A_LR (share of A's internal weight between its L and R blocks), A_none (share of A's internal weight touching the none
block), pref_<src> = (to A-R - to A-L) / (to A-L + A-R) for src in C-, C+, L1, L2; and for stick states drawn
uniformly on the left (cond R: theta in [-90, 0) deg), the right (L) and both (all), omega in [-4, 4] rad/s:
D_<cond> (map equation of the stimulus-driven walk), p_<group>_<cond> (visit shares) and the 7-way readout's
P(none), P(L), P(R) (summed over strengths) at the snapshot's beta."""
import argparse
import csv
import html
import json
import math
import pathlib
import re

import numpy as np

from experiments.structure import walk_L
from experiments.wall_analysis import DOWN, INK, LINE, MUTED, SEQ, SURFACE, UP, fmt, paired_p
from mapstdp import core
from models.basic import ALPHA, N_HOPS, block_shares

from .run import N_BLOCKS, stick_stimulus

HERE = pathlib.Path(__file__).resolve().parent
GROUPS = ("C-", "C+", "L1", "L2", "A-none", "A-L", "A-R")
NODE_LABEL = ("θ<0", "θ>0", "L1", "L2", "none", "L", "R")
A_NAMES = {1: ("A",), 3: ("A-none", "A-L", "A-R"), 7: ("A-none", "A-Lw", "A-Lm", "A-Ls", "A-Rw", "A-Rm", "A-Rs")}


def comm_names(roles):
    """Community labels in module order: C, L1, L2, then A's one, three or seven parts."""
    n_l, n_a = int((roles == "L").sum()), int((roles == "A").sum())
    return ("C", *(f"L{i + 1}" for i in range(n_l)), *A_NAMES.get(n_a, tuple(f"A{i + 1}" for i in range(n_a))))
STATE_SEED = 31337
CRIT_FRAC, CRIT_WIN = 0.5, 20  # convergence: a CRIT_WIN-episode mean return >= CRIT_FRAC x max_steps


def to_criterion(returns, max_steps):
    """Episodes until the CRIT_WIN-episode running mean of the return first reaches CRIT_FRAC x max_steps (the
    return of an episode spent that fraction of max_steps in the band, before push costs); None if never."""
    r = np.asarray(returns, float)
    if len(r) < CRIT_WIN:
        return None
    m = np.convolve(r, np.ones(CRIT_WIN) / CRIT_WIN, "valid")
    hit = np.flatnonzero(m >= CRIT_FRAC * max_steps)
    return int(hit[0] + CRIT_WIN) if len(hit) else None


def groups(m, roles):
    g = np.full(len(m), -1)
    ctrl = np.flatnonzero(roles[m] == "C")
    g[ctrl[:len(ctrl) // 2]], g[ctrl[len(ctrl) // 2:]] = 0, 1
    for i, k in enumerate(np.flatnonzero(roles == "L")):
        g[m == k] = 2 + i
    a = np.flatnonzero(roles[m] == "A")
    blk = np.arange(len(a)) * N_BLOCKS // len(a)
    g[a] = np.where(blk == 0, 4, np.where(blk <= 3, 5, 6))
    assert (g >= 0).all()
    return g


def readout7(m, roles):
    """The 7-way readout partition (none, L w/m/s, R w/m/s) used for every snapshot's policy metrics."""
    a0 = int(np.flatnonzero(roles == "A")[0])
    idx = np.flatnonzero(roles[m] == "A")
    mr = m.copy()
    mr[idx] = a0 + np.arange(len(idx)) * N_BLOCKS // len(idx)
    return mr, np.r_[roles[:a0], ["A"] * N_BLOCKS], a0 + N_BLOCKS


def states(n):
    r = np.random.default_rng(STATE_SEED)
    th, om = r.uniform(0, math.pi / 2, n), r.uniform(-4, 4, n)
    return {"R": np.c_[-th, om], "L": np.c_[th, om], "all": np.c_[np.r_[-th[: n // 2], th[n // 2:]], om]}


def load_run(path):
    z = np.load(path, allow_pickle=False)
    eps = sorted(int(re.fullmatch(r"W_ep(\d+)", k)[1]) for k in z.files if k.startswith("W_ep"))
    return dict(seed=int(json.loads(str(z["config"]))["seed"]), eps=eps,
                W={e: z[f"W_ep{e}"].astype(float) for e in eps},
                beta={e: float(z[f"beta_ep{e}"]) for e in eps}, m=z["m"], roles=z["roles"].astype(str),
                phases=json.loads(str(z["phases"])))


def phase_of(ep, phases):
    if ep == 0:
        return "0:init"
    end = 0
    for i, (k, n, _) in enumerate(phases):
        end += n
        if ep <= end:
            return f"{i + 1}:{k}"
    raise ValueError(ep)


def phase_ends(phases):
    out, end = [(0, "init")], 0
    for k, n, _ in phases:
        end += n
        out.append((end, f"after {k}"))
    return out


def metrics(W, beta, run, obs):
    m, roles, g = run["m"], run["roles"], run["g"]
    K = len(roles)
    mr, rroles, Kr = run["r7"]
    Hg = np.eye(len(GROUPS))[g]
    G = Hg.T @ W @ Hg / W.sum()
    same = m[:, None] == m[None, :]
    persist = np.bincount(m, (W * same).sum(0) / W.sum(0), K) / np.bincount(m, minlength=K)
    out = dict(L_W=walk_L(W, m, K), **block_shares(W, m, roles),
               **{f"persist_{c}": float(x) for c, x in zip(comm_names(roles), persist)})
    a = G[4:, 4:]
    out["A_LR"] = float((a[1, 2] + a[2, 1]) / a.sum())
    out["A_none"] = float((a[0].sum() + a[:, 0].sum() - a[0, 0]) / a.sum())
    for i, s in enumerate(GROUPS[:4]):
        out[f"pref_{s}"] = float((G[6, i] - G[5, i]) / max(G[5, i] + G[6, i], 1e-300))
    for c, X in obs.items():
        D, P, pol = [], [], []
        for o in X:
            pi = core.flow(W, stick_stimulus(o, m, roles), ALPHA, N_HOPS)
            p, q, _, _ = core.module_stats(W, pi, m, K)
            D.append(core.map_equation(p, q, pi))
            P.append(np.bincount(g, pi, len(GROUPS)))
            pr = core.policy(np.bincount(mr, pi, Kr), rroles, beta)
            pol.append([pr[0], pr[1:4].sum(), pr[4:].sum()])
        out[f"D_{c}"] = float(np.mean(D))
        out.update({f"p_{s}_{c}": float(x) for s, x in zip(GROUPS, np.mean(P, 0))})
        out.update({f"P{s}_{c}": float(x) for s, x in zip(("none", "L", "R"), np.mean(pol, 0))})
    return out, G


# ------------------------------------------------------------------ figure
PW, PH, RAD = 360, 300, 21
POS = {0: (62, 100), 1: (62, 220), 2: (180, 100), 3: (180, 220), 4: (298, 72), 5: (298, 160), 6: (298, 248)}


def _edge(x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    n = math.hypot(dx, dy)
    nx, ny = dy / n, -dx / n
    bend = 40 if abs(dx) > 150 else 14
    cx, cy = (x0 + x1) / 2 + bend * nx, (y0 + y1) / 2 + bend * ny

    def trim(px, py, qx, qy, r):
        vx, vy = qx - px, qy - py
        d = math.hypot(vx, vy)
        return px + r * vx / d, py + r * vy / d
    sx, sy = trim(x0, y0, cx, cy, RAD + 1)
    ex, ey = trim(x1, y1, cx, cy, RAD + 5)
    return f"M{sx:.1f},{sy:.1f} Q{cx:.1f},{cy:.1f} {ex:.1f},{ey:.1f}", (cx, cy)


def _seq(x, top):
    return SEQ[int(round(min(max(x / max(top, 1e-12), 0), 1) * (len(SEQ) - 1)))]


def panel(G, ox, oy, title, sub, delta, top_within, scale, a_label="A (one community)"):
    out = [f'<g transform="translate({ox},{oy})">',
           f'<text x="8" y="18" font-size="13" font-weight="600" fill="{INK}">{html.escape(title)}</text>',
           f'<text x="8" y="34" font-size="11" fill="{MUTED}">{html.escape(sub)}</text>']
    for (a, b), lab in (((0, 1), "C (controller)"), ((4, 6), a_label)):
        x = POS[a][0]
        out.append(f'<rect x="{x - RAD - 9}" y="{POS[a][1] - RAD - 9}" width="{2 * RAD + 18}" '
                   f'height="{POS[b][1] - POS[a][1] + 2 * RAD + 18}" rx="10" fill="none" stroke="{LINE}" '
                   f'stroke-dasharray="4 3"/>')
        out.append(f'<text x="{x}" y="{POS[b][1] + RAD + 24}" font-size="10" fill="{MUTED}" '
                   f'text-anchor="middle">{lab}</text>')
    edges = sorted((abs(G[i, j]), i, j) for i in range(7) for j in range(7)
                   if i != j and abs(G[i, j]) >= (0.0015 if delta else 0.003))
    for _, post, pre in edges:
        w = G[post, pre]
        d, (cx, cy) = _edge(*POS[pre], *POS[post])
        col, mk = ((UP, "up") if w > 0 else (DOWN, "down")) if delta else (MUTED, "ink")
        tip = html.escape(f"{GROUPS[pre]} → {GROUPS[post]}: " + (f"{100 * w:+.2f} pp" if delta else
                                                                  f"{100 * w:.2f}% of total weight"))
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{min(0.8 + scale * abs(w), 8):.2f}" '
                   f'stroke-opacity="0.75" stroke-linecap="round" marker-end="url(#arr-{mk})">'
                   f'<title>{tip}</title></path>')
        if abs(w) >= 0.01 and pre > 1:
            out.append(f'<text x="{cx:.0f}" y="{cy:.0f}" font-size="9" fill="{INK}" text-anchor="middle" '
                       f'paint-order="stroke" stroke="{SURFACE}" stroke-width="3">'
                       + (f"{100 * w:+.1f}" if delta else f"{100 * w:.1f}%") + "</text>")
    for i, (x, y) in POS.items():
        wv = G[i, i]
        if delta:
            out.append(f'<circle cx="{x}" cy="{y}" r="{RAD}" fill="{SURFACE}" stroke="{UP if wv > 0 else DOWN}" '
                       f'stroke-width="{min(1 + scale * abs(wv), 8):.2f}"><title>within {GROUPS[i]}: '
                       f'{100 * wv:+.2f} pp</title></circle>')
            val = f"{100 * wv:+.1f}"
        else:
            out.append(f'<circle cx="{x}" cy="{y}" r="{RAD}" fill="{_seq(wv, top_within)}" stroke="{INK}">'
                       f'<title>within {GROUPS[i]}: {100 * wv:.2f}% of total weight</title></circle>')
            val = f"{100 * wv:.1f}%"
        out.append(f'<text x="{x}" y="{y - 1}" font-size="11" font-weight="600" fill="{INK}" '
                   f'text-anchor="middle">{html.escape(NODE_LABEL[i])}</text>')
        out.append(f'<text x="{x}" y="{y + 11}" font-size="9" fill="{INK}" text-anchor="middle">{val}</text>')
    return out + ["</g>"]


def svg(ends, Gmean, LW, n, n_a=1):
    cols = len(ends)
    width, height = cols * PW + 20, 2 * PH + 30
    top = max(np.diag(Gm).max() for Gm in Gmean)
    cross = max((Gm - np.diag(np.diag(Gm))).max() for Gm in Gmean)
    dmax = max(np.abs(Gmean[i + 1] - Gmean[i]).max() for i in range(cols - 1))
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
         f'font-family="Inter, Helvetica, Arial, sans-serif">', f'<rect width="100%" height="100%" fill="{SURFACE}"/>',
         "<defs>"]
    for k, c in (("ink", MUTED), ("up", UP), ("down", DOWN)):
        s.append(f'<marker id="arr-{k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
                 f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    s.append("</defs>")
    for i, ((ep, lab), Gm) in enumerate(zip(ends, Gmean)):
        s += panel(Gm, 10 + i * PW, 10, f"{lab} (episode {ep})", f"L_W {LW[i]:.3f} bits · mean of {n} seeds", False,
                   top, 7 / max(cross, 1e-12), a_label="A (one community)" if n_a == 1 else f"A ({n_a} communities)")
    for i in range(cols - 1):
        s += panel(Gmean[i + 1] - Gmean[i], 10 + (i + 1) * PW, 10 + PH, f"{ends[i + 1][1]} − {ends[i][1]}",
                   f"ΔL_W {LW[i + 1] - LW[i]:+.3f} bits · percentage points", True, top, 7 / max(dmax, 1e-12),
                   a_label="A (one community)" if n_a == 1 else f"A ({n_a} communities)")
    lines = ["How to read", "Top: arrows pre → post group; width ∝ share", "of the total weight (hidden below 0.3%).",
             "Node shade and % = weight within the group.", "Values from 1%, except controller routing",
             "(hover any arrow for its value).", "", "Bottom: change from the previous phase end,",
             "in percentage points of the total weight:", "@", "within the group.", "",
             "θ<0 / θ>0: controller neurons tuned to a stick", "leaning left / right (C is one community).",
             *(("A is one community for the map term;", "none / L / R are its readout blocks") if n_a == 1 else
               (f"A is {n_a} communities for the map term", "(--a-split); none / L / R group them")),
             "(L and R merge their three strengths)."]
    s.append(f'<g transform="translate(22,{PH + 34})" font-size="11">')
    for k, t in enumerate(lines):
        if t == "@":
            s.append(f'<text y="{k * 16}" fill="{MUTED}"><tspan fill="{UP}" font-weight="600">red</tspan> = more, '
                     f'<tspan fill="{DOWN}" font-weight="600">blue</tspan> = less; ring = change</text>')
        else:
            s.append(f'<text y="{k * 16}" fill="{INK if k == 0 else MUTED}"' + (' font-weight="600"' if k == 0 else "")
                     + f">{html.escape(t)}</text>")
    s.append("</g></svg>")
    return "\n".join(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", nargs="?", default=str(HERE / "results" / "dynamic"), help="a results/<regime> folder")
    ap.add_argument("--states", type=int, default=200)
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    runs = [load_run(p) for p in sorted(d.glob("s*.npz")) if not p.name.endswith(".ckpt.npz")]
    assert runs, f"no s<seed>.npz in {d}"
    obs = states(a.states)
    rows, Gs = [], {}
    for run in runs:
        run["g"], run["r7"] = groups(run["m"], run["roles"]), readout7(run["m"], run["roles"])
        for ep in run["eps"]:
            mt, G = metrics(run["W"][ep], run["beta"][ep], run, obs)
            rows.append(dict(seed=run["seed"], episode=ep, phase=phase_of(ep, run["phases"]), beta=run["beta"][ep],
                             **mt))
            Gs[run["seed"], ep] = G
        print(f"seed {run['seed']}: {len(run['eps'])} snapshots", flush=True)
    keys = list(rows[0])
    with open(out / "snapshots.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    ends, seeds = phase_ends(runs[0]["phases"]), sorted(r["seed"] for r in runs)
    at = {(r["seed"], r["episode"]): r for r in rows}
    md = [f"# Initialisation prelim test: {d.name}", "", f"Seeds: {', '.join(map(str, seeds))}. Phases: "
          + ", ".join(f"{k} × {n} (snapshot every {e})" for k, n, e in runs[0]["phases"]) + ".", "",
          "## Training returns", "", "Return = steps in the ±5° band minus push costs. Mean over each phase's "
          "episodes and over its last 50 (mean ± sd over seeds).", "", "| phase | all episodes | last 50 |",
          "| --- | --- | --- |"]
    res = {s: json.loads((d / f"s{s}.json").read_text()) for s in seeds if (d / f"s{s}.json").exists()}
    start = 0
    for i, (k, n, _) in enumerate(runs[0]["phases"]):
        if res:
            md.append(f"| {i + 1}: {k} ({n}) | {fmt([np.mean(r['returns'][start:start + n]) for r in res.values()])} | "
                      f"{fmt([np.mean(r['returns'][start + n - min(50, n):start + n]) for r in res.values()])} |")
        start += n
    md += ["", "## Convergence", "", f"Episodes into each phase until the mean return over {CRIT_WIN} consecutive "
           f"episodes first reaches {CRIT_FRAC:.0%} of the phase's best possible return ({CRIT_FRAC:.0%} of "
           "max_steps steps in the band); 'not reached' counts as the phase length. Mean ± sd over seeds, and how many "
           "seeds reached it.", "", "| phase | episodes to criterion | seeds reaching it |", "| --- | --- | --- |"]
    start = 0
    for i, (k, n, _) in enumerate(runs[0]["phases"]):
        if res:
            hits = [to_criterion(r["returns"][start:start + n], r.get("max_steps", 2000)) for r in res.values()]
            md.append(f"| {i + 1}: {k} ({n}) | {fmt([n if h is None else h for h in hits])} | "
                      f"{sum(h is not None for h in hits)} / {len(hits)} |")
        start += n
    md += ["", "## Structure and walk at each phase end", "", "Mean ± sd over seeds; Δ = change from the previous "
           "phase end (two-sided paired Wilcoxon p over seeds; with 5 seeds the smallest possible p is 0.0625).", "",
           "| metric | " + " | ".join(f"{lab} (ep {ep})" for ep, lab in ends) + " | "
           + " | ".join(f"Δ {ends[i + 1][1]} (p)" for i in range(len(ends) - 1)) + " |",
           "| --- " * (2 * len(ends)) + "|"]
    for k in keys[3:]:
        vals = [[at[s, ep][k] for s in seeds] for ep, _ in ends]
        md.append(f"| {k} | " + " | ".join([fmt(v) for v in vals] + [
            f"{np.mean(np.subtract(vals[i + 1], vals[i])):+.3f} ({paired_p(vals[i], vals[i + 1]):.3g})"
            for i in range(len(ends) - 1)]) + " |")
    evals = {s: json.loads((d / f"eval_s{s}.json").read_text()) for s in seeds if (d / f"eval_s{s}.json").exists()}
    if evals:
        er = []
        for s, ev in evals.items():
            for r in ev["results"]:
                eps = r["episodes"]
                acts = np.mean([e["actions"] for e in eps], 0)
                sh = np.mean([e["shares"] for e in eps], 0)
                row = dict(seed=s, network_episode=r["network_episode"], condition=r["condition"], ret=r["mean"],
                           length=float(np.mean([e["length"] for e in eps])),
                           in_band=float(np.mean([e["in_band"] for e in eps])),
                           abs_theta_deg=float(np.mean([e["abs_theta_deg"] for e in eps])),
                           act_none=float(acts[0]))
                if r["condition"] == "R":
                    row.update(act_L=0.0, act_R=float(acts[1:].sum()))
                else:
                    row.update(act_L=float(acts[1:4].sum()), act_R=float(acts[4:].sum()))
                row.update({f"p_{lab}": float(x) for lab, x in zip(r["share_labels"], sh)},
                           D_visited=float(np.mean([e["D"] for e in eps])))
                er.append(row)
        with open(out / "eval.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(er[0]))
            w.writeheader()
            w.writerows(er)
        cols = [k for k in er[0] if k not in ("seed", "network_episode", "condition")]
        md += ["", "## Frozen tests", "", f"Plasticity off, {next(iter(evals.values()))['episodes']} episodes per "
               "seed, with the tested condition's readout; per-seed means, then mean ± sd over seeds. act_*: fraction "
               "of steps with no push / a left push / a right push; p_*: mean walk visit shares over the visited "
               "frames.", "", "| network | condition | " + " | ".join(cols) + " |", "| --- " * (len(cols) + 2) + "|"]
        for key in sorted({(r["network_episode"], r["condition"]) for r in er}):
            sel = [r for r in er if (r["network_episode"], r["condition"]) == key]
            md.append(f"| ep {key[0]} ({phase_of(key[0], runs[0]['phases']).split(':')[1]}) | {key[1]} | "
                      + " | ".join(fmt([r[c] for r in sel]) for c in cols) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    Gmean = [np.mean([Gs[s, ep] for s in seeds], 0) for ep, _ in ends]
    LW = [float(np.mean([at[s, ep]["L_W"] for s in seeds])) for ep, _ in ends]
    n_a = int((runs[0]["roles"] == "A").sum())
    (out / "structure.svg").write_text(svg(ends, Gmean, LW, len(seeds), n_a), encoding="utf-8")
    print(f"wrote {out}/snapshots.csv, summary.md, structure.svg" + (", eval.csv" if evals else ""))


if __name__ == "__main__":
    main()
