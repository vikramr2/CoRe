"""Iteration 019: analysis of the wall-transfer runs (experiments/wall_transfer.py). Run from the repo root:
  python -m experiments.wall_analysis DIR [--obs 100]   (DIR holds s<S>.npz, s<S>.json and eval_s<S>.json)
    -> DIR/analysis/snapshots.csv   every snapshot of every seed: the metrics below
       DIR/analysis/summary.md      training returns per phase; metrics at each phase end (mean +- sd over seeds) and
                                    their change between consecutive phase ends (paired Wilcoxon over seeds); frozen
                                    evaluations per network and condition
       DIR/analysis/eval.csv        one row per (seed, network, condition)
       DIR/analysis/structure.svg   node-link figure: mean weight shares between the six readout groups at each phase
                                    end (top) and their change between phase ends (bottom)
Groups (nodes): the controller's x < 0 and x > 0 halves (C-, C+; xgrid neuron order), L1, L2, and the action
community's left and right halves (A-left, A-right). The communities of the walk are C, L1, L2, A.
Metrics per snapshot:
  L_W                map equation (bits) of W's own walk, uniform teleportation (experiments.structure.walk_L)
  blocks             basic.block_shares (within, C->A, C->L, A<->A, A<->L, L<->L, ->C)
  persist_<c>        mean share of a neuron's outgoing weight that stays in its community (evaluate()'s persist)
  A_cross_half       share of the A community's internal weight that runs between its halves (0.5 = unsorted)
  pref_<src>         side preference of a group's weight into A: (to A-right - to A-left) / (to A); src C-, C+, L1, L2
  per condition R, L, std (stimuli: states a random policy visits in that environment, fixed seed):
    D_<cond>         mean map equation (bits) of the stimulus-driven flow (Eq. 1a, n hops), p_<group>_<cond> mean visit
                     share of each group, Pright_<cond> mean P(right) (Eq. 1d / 1e on the halves, snapshot's beta)
"""
import argparse
import csv
import html
import json
import pathlib
import re

import numpy as np
from scipy.stats import wilcoxon

from experiments.structure import walk_L
from mapstdp import core
from models.basic import ALPHA, N_HOPS, block_shares
from models.helpers.tasks import WALL_ENVS, random_states, xgrid_stimulus

GROUPS = ("C-", "C+", "L1", "L2", "A-left", "A-right")
COMMS = ("C", "L1", "L2", "A")
CONDS = ("R", "L", "std")
OBS_SEED = 24680
INK, MUTED, SURFACE, LINE = "#2b2b2a", "#6b6b68", "#fcfcfb", "#d9d8d4"
SEQ = ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab"]  # within-group share (structure.py's sequential blue)
UP, DOWN = "#c53030", "#1c5cab"  # change: more / less weight (structure.py's diverging poles)


def groups(m, roles, mr):
    """Group index (GROUPS order) of every neuron."""
    g = np.full(len(m), -1)
    ctrl = np.flatnonzero(roles[m] == "C")
    g[ctrl[:len(ctrl) // 2]], g[ctrl[len(ctrl) // 2:]] = 0, 1
    for i, k in enumerate(np.flatnonzero(roles == "L")):
        g[m == k] = 2 + i
    for i, k in enumerate(sorted(set(mr[roles[m] == "A"]))):
        g[mr == k] = 4 + i
    assert (g >= 0).all() and len(set(g)) == len(GROUPS), "expected C, L1, L2 and one action community in halves"
    return g


def load_run(path):
    z = np.load(path, allow_pickle=False)
    eps = sorted(int(re.fullmatch(r"W_ep(\d+)", k)[1]) for k in z.files if k.startswith("W_ep"))
    return dict(seed=int(json.loads(str(z["config"]))["seed"]), eps=eps,
                W={e: z[f"W_ep{e}"].astype(float) for e in eps}, beta={e: float(z[f"beta_ep{e}"]) for e in eps},
                m=z["m"], roles=z["roles"].astype(str), mr=z["mr"], rroles=z["rroles"].astype(str),
                phases=json.loads(str(z["phases"])))


def phase_of(ep, phases):
    """'init' for 0, else the phase (key with its index, e.g. 1:L) whose range holds ep."""
    if ep == 0:
        return "0:init"
    end = 0
    for i, (k, n, _) in enumerate(phases):
        end += n
        if ep <= end:
            return f"{i + 1}:{k}"
    raise ValueError(ep)


def phase_ends(phases):
    """[(episode, label)] of the initial network and every phase's last episode."""
    out, end = [(0, "init")], 0
    for k, n, _ in phases:
        end += n
        out.append((end, f"after {k}"))
    return out


def stimuli(n):
    """{cond: [v(o)]} on n random-policy states per condition (the encoder needs only m and roles, set per run)."""
    return {c: random_states(WALL_ENVS[c], 2, n, OBS_SEED) for c in CONDS}


def metrics(W, beta, run, obs):
    m, roles, mr, rroles = run["m"], run["roles"], run["mr"], run["rroles"]
    K, Kr, g = len(roles), len(rroles), run["g"]
    Hg = np.eye(len(GROUPS))[g]
    G = Hg.T @ W @ Hg / W.sum()  # [post group, pre group] share of the total weight
    same = m[:, None] == m[None, :]
    persist = np.bincount(m, (W * same).sum(0) / W.sum(0), K) / np.bincount(m, minlength=K)
    out = dict(L_W=walk_L(W, m, K), **block_shares(W, m, roles), **{f"persist_{c}": float(x)
                                                                     for c, x in zip(COMMS, persist)})
    a = G[4:, 4:]
    out["A_cross_half"] = float((a[0, 1] + a[1, 0]) / a.sum())
    for i, s in enumerate(GROUPS[:4]):
        out[f"pref_{s}"] = float((G[5, i] - G[4, i]) / max(G[4, i] + G[5, i], 1e-300))
    for c in CONDS:
        D, P, pr = [], [], []
        for o in obs[c]:
            pi = core.flow(W, xgrid_stimulus(o, m, roles), ALPHA, N_HOPS)
            p, q, _, _ = core.module_stats(W, pi, m, K)
            D.append(core.map_equation(p, q, pi))
            P.append(np.bincount(g, pi, len(GROUPS)))
            pr.append(core.policy(np.bincount(mr, pi, Kr), rroles, beta)[-1])
        out[f"D_{c}"], out[f"Pright_{c}"] = float(np.mean(D)), float(np.mean(pr))
        out.update({f"p_{s}_{c}": float(x) for s, x in zip(GROUPS, np.mean(P, 0))})
    return out, G


def fmt(xs):
    xs = np.asarray(xs, float)
    return f"{xs.mean():.3f} ± {xs.std(ddof=1) if len(xs) > 1 else 0:.3f}"


def paired_p(a, b):
    d = np.asarray(b) - np.asarray(a)
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan")
    return float(wilcoxon(a, b).pvalue)


# ---------------------------------------------------------------- SVG

PW, PH = 360, 280
POS = {0: (62, 92), 1: (62, 200), 2: (180, 92), 3: (180, 200), 4: (298, 92), 5: (298, 200)}
NODE_LABEL = ("x<0", "x>0", "L1", "L2", "left", "right")
R = 22


def _edge(x0, y0, x1, y1):
    """Quadratic edge from (x0, y0) to (x1, y1), trimmed at both node rims, bent to the left of its direction (more for
    the long C -> A edges, so they clear the latent nodes)."""
    dx, dy = x1 - x0, y1 - y0
    bend = 46 if abs(dx) > 150 else 16
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    nx, ny = uy, -ux
    cx, cy = (x0 + x1) / 2 + bend * nx, (y0 + y1) / 2 + bend * ny
    def trim(px, py, qx, qy, r):
        vx, vy = qx - px, qy - py
        n = np.hypot(vx, vy)
        return px + r * vx / n, py + r * vy / n
    sx, sy = trim(x0, y0, cx, cy, R + 1)
    ex, ey = trim(x1, y1, cx, cy, R + 5)
    return f"M{sx:.1f},{sy:.1f} Q{cx:.1f},{cy:.1f} {ex:.1f},{ey:.1f}", (cx, cy)


def _seq(x, top):
    t = min(max(x / max(top, 1e-12), 0), 1) * (len(SEQ) - 1)
    return SEQ[int(round(t))]


def panel(G, ox, oy, title, sub, delta=False, top_within=1.0, scale=1.0):
    """One panel: nodes (fill: within-group share, or ring for its change) and directed edges pre -> post."""
    out = [f'<g transform="translate({ox},{oy})">',
           f'<text x="8" y="18" font-size="13" font-weight="600" fill="{INK}">{html.escape(title)}</text>',
           f'<text x="8" y="34" font-size="11" fill="{MUTED}">{html.escape(sub)}</text>']
    for (a, b), lab in (((0, 1), "C (controller)"), ((4, 5), "A (one community)")):
        x = POS[a][0]
        out.append(f'<rect x="{x - R - 9}" y="{POS[a][1] - R - 9}" width="{2 * R + 18}" '
                   f'height="{POS[b][1] - POS[a][1] + 2 * R + 18}" rx="10" fill="none" stroke="{LINE}" '
                   f'stroke-dasharray="4 3"/>')
        out.append(f'<text x="{x}" y="{POS[b][1] + R + 24}" font-size="10" fill="{MUTED}" '
                   f'text-anchor="middle">{lab}</text>')
    edges = []
    for post in range(6):
        for pre in range(6):
            if post == pre:
                continue
            w = G[post, pre]
            if (abs(w) if delta else w) < (0.0015 if delta else 0.003):
                continue
            edges.append((abs(w), post, pre, w))
    for _, post, pre, w in sorted(edges):
        d, (cx, cy) = _edge(*POS[pre], *POS[post])
        col = (UP if w > 0 else DOWN) if delta else MUTED
        width = min(0.8 + scale * abs(w), 8)
        tip = html.escape(f"{GROUPS[pre]} → {GROUPS[post]}: {100 * w:+.2f} pp" if delta else
                          f"{GROUPS[pre]} → {GROUPS[post]}: {100 * w:.2f}% of total weight")
        mk = ("up" if w > 0 else "down") if delta else "ink"
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width:.2f}" stroke-opacity="0.75" '
                   f'stroke-linecap="round" marker-end="url(#arr-{mk})"><title>{tip}</title></path>')
        if abs(w) >= 0.01 and pre > 1:  # routing (C -> *) values: hover / summary.md
            out.append(f'<text x="{cx:.0f}" y="{cy:.0f}" font-size="9" fill="{INK}" text-anchor="middle" '
                       f'paint-order="stroke" stroke="{SURFACE}" stroke-width="3">'
                       + (f'{100 * w:+.1f}' if delta else f'{100 * w:.1f}%') + '</text>')
    for i, (x, y) in POS.items():
        wv = G[i, i]
        if delta:
            ring = UP if wv > 0 else DOWN
            out.append(f'<circle cx="{x}" cy="{y}" r="{R}" fill="{SURFACE}" stroke="{ring}" '
                       f'stroke-width="{min(1 + scale * abs(wv), 8):.2f}"><title>within {GROUPS[i]}: '
                       f'{100 * wv:+.2f} pp</title></circle>')
            val = f"{100 * wv:+.1f}"
        else:
            out.append(f'<circle cx="{x}" cy="{y}" r="{R}" fill="{_seq(wv, top_within)}" stroke="{INK}" '
                       f'stroke-width="1"><title>within {GROUPS[i]}: {100 * wv:.2f}% of total weight</title></circle>')
            val = f"{100 * wv:.1f}%"
        out.append(f'<text x="{x}" y="{y - 1}" font-size="11" font-weight="600" fill="{INK}" '
                   f'text-anchor="middle">{html.escape(NODE_LABEL[i])}</text>')
        out.append(f'<text x="{x}" y="{y + 11}" font-size="9" fill="{INK}" text-anchor="middle">{val}</text>')
    out.append("</g>")
    return out


def svg(ends, Gmean, LW, n):
    """structure.svg: top row the mean group weight table at each phase end, bottom row the change between ends."""
    cols = len(ends)
    width, height = cols * PW + 20, 2 * PH + 20
    top_within = max(np.diag(Gm).max() for Gm in Gmean)
    cross = max((Gm - np.diag(np.diag(Gm))).max() for Gm in Gmean)
    dmax = max(np.abs(Gmean[i + 1] - Gmean[i]).max() for i in range(cols - 1)) if cols > 1 else 1
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
         f'font-family="Inter, Helvetica, Arial, sans-serif">',
         f'<rect width="100%" height="100%" fill="{SURFACE}"/>', "<defs>"]
    for k, c in (("ink", MUTED), ("up", UP), ("down", DOWN)):
        s.append(f'<marker id="arr-{k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
                 f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    s.append("</defs>")
    for i, ((ep, lab), Gm) in enumerate(zip(ends, Gmean)):
        s += panel(Gm, 10 + i * PW, 10, f"{lab} (episode {ep})", f"L_W {LW[i]:.3f} bits · mean of {n} seeds",
                   top_within=top_within, scale=7 / max(cross, 1e-12))
    for i in range(cols - 1):
        s += panel(Gmean[i + 1] - Gmean[i], 10 + (i + 1) * PW, 10 + PH,
                   f"{ends[i + 1][1]} − {ends[i][1]}", f"ΔL_W {LW[i + 1] - LW[i]:+.3f} bits · percentage points",
                   delta=True, scale=7 / max(dmax, 1e-12))
    lines = [("How to read", INK, True),
             ("Top: arrows pre → post group; width ∝ share", MUTED, False),
             ("of the total weight (hidden below 0.3%).", MUTED, False),
             ("Node shade and % = weight within the group.", MUTED, False),
             ("Arrow values from 1%, except controller", MUTED, False),
             ("routing (hover any arrow for its value).", MUTED, False),
             ("", MUTED, False),
             ("Bottom: change from the previous phase end,", MUTED, False),
             ("in percentage points of the total weight:", MUTED, False),
             ("red = more weight, blue = less; ring = change", UP, False),
             ("within the group.", MUTED, False),
             ("", MUTED, False),
             ("x<0 / x>0: controller neurons tuned to the", MUTED, False),
             ("cart's left / right half. A is one community", MUTED, False),
             ("for the map term; left / right are its", MUTED, False),
             ("readout halves.", MUTED, False)]
    s.append(f'<g transform="translate(22,{PH + 30})" font-size="11">')
    for k, (t, c, b) in enumerate(lines):
        if k == 9:
            s.append(f'<text y="{k * 16}" fill="{MUTED}"><tspan fill="{UP}" font-weight="600">red</tspan> = more, '
                     f'<tspan fill="{DOWN}" font-weight="600">blue</tspan> = less; ring = change</text>')
            continue
        s.append(f'<text y="{k * 16}" fill="{c}"' + (' font-weight="600"' if b else "") + f'>{html.escape(t)}</text>')
    s.append("</g></svg>")
    return "\n".join(s)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--obs", type=int, default=100, help="random-policy states per condition for the walk metrics")
    a = ap.parse_args()
    d = pathlib.Path(a.dir)
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    runs = [load_run(p) for p in sorted(d.glob("s*.npz")) if not p.name.endswith(".ckpt.npz")]
    assert runs, f"no s<seed>.npz in {d}"
    obs = stimuli(a.obs)
    rows, Gs = [], {}
    for run in runs:
        run["g"] = groups(run["m"], run["roles"], run["mr"])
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

    ends = phase_ends(runs[0]["phases"])
    seeds = sorted(r["seed"] for r in runs)
    at = {(r["seed"], r["episode"]): r for r in rows}
    metric_keys = [k for k in keys if k not in ("seed", "episode", "phase")]
    md = [f"# Wall transfer: {d.name}", "", f"Seeds: {', '.join(map(str, seeds))}. Phases: "
          + ", ".join(f"{k} × {n} (snapshot every {e})" for k, n, e in runs[0]["phases"]) + ".", ""]

    md += ["## Training returns", "", "Mean return over each phase's episodes, and over its last 50 (mean ± sd over "
           "seeds).", "", "| phase | all episodes | last 50 |", "| --- | --- | --- |"]
    res = {s: json.loads((d / f"s{s}.json").read_text()) for s in seeds if (d / f"s{s}.json").exists()}
    start = 0
    for i, (k, n, _) in enumerate(runs[0]["phases"]):
        if res:
            allm = [np.mean(r["returns"][start:start + n]) for r in res.values()]
            last = [np.mean(r["returns"][start + n - min(50, n):start + n]) for r in res.values()]
            md.append(f"| {i + 1}: {k} ({n}) | {fmt(allm)} | {fmt(last)} |")
        start += n

    md += ["", "## Structure at each phase end", "", "Mean ± sd over seeds. Δ columns: change from the previous phase "
           "end, with the two-sided paired Wilcoxon p over seeds (5 seeds: the smallest possible p is 0.0625).", "",
           "| metric | " + " | ".join(f"{lab} (ep {ep})" for ep, lab in ends) + " | "
           + " | ".join(f"Δ {ends[i + 1][1]} (p)" for i in range(len(ends) - 1)) + " |",
           "| --- " * (2 * len(ends)) + "|"]
    for k in metric_keys:
        vals = [[at[s, ep][k] for s in seeds] for ep, _ in ends]
        cells = [fmt(v) for v in vals]
        dl = [f"{np.mean(np.subtract(vals[i + 1], vals[i])):+.3f} ({paired_p(vals[i], vals[i + 1]):.3g})"
              for i in range(len(ends) - 1)]
        md.append(f"| {k} | " + " | ".join(cells + dl) + " |")

    evals = {s: json.loads((d / f"eval_s{s}.json").read_text()) for s in seeds if (d / f"eval_s{s}.json").exists()}
    if evals:
        erows = []
        for s, ev in evals.items():
            for r in ev["results"]:
                eps = r["episodes"]
                sh = np.mean([e["shares"] for e in eps], 0)
                labs = ["C", "L1", "L2", "A-left", "A-right", "C-", "C+"]
                erows.append(dict(seed=s, network_episode=r["network_episode"], condition=r["condition"],
                                  ret=r["mean"], length=float(np.mean([e["length"] for e in eps])),
                                  frac_right=float(np.mean([e["frac_right"] for e in eps])),
                                  P_right=float(np.mean([e["P_right"] for e in eps])),
                                  D_visited=float(np.mean([e["D"] for e in eps])),
                                  bounces=float(np.mean([e["bounces"] for e in eps])),
                                  **{f"p_{x}": float(y) for x, y in zip(labs, sh)},
                                  D_heldout=r["held_out"]["D"], persist_LA=r["held_out"]["persist_LA"]))
        with open(out / "eval.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(erows[0]))
            w.writeheader()
            w.writerows(erows)
        cols = [k for k in erows[0] if k not in ("seed", "network_episode", "condition")]
        n_ep = next(iter(evals.values()))["episodes"]
        md += ["", "## Frozen evaluations", "", f"Plasticity off, {n_ep} episodes per "
               "seed; per-seed means, then mean ± sd over seeds. p_*: mean visit share of the walk over the visited "
               "frames; D_visited: map equation of those frames' walk; D_heldout: evaluate()'s D on the standard "
               "held-out stimuli.", "",
               "| network | condition | " + " | ".join(cols) + " |", "| --- " * (len(cols) + 2) + "|"]
        for key in sorted({(r["network_episode"], r["condition"]) for r in erows}):
            sel = [r for r in erows if (r["network_episode"], r["condition"]) == key]
            md.append(f"| ep {key[0]} ({phase_of(key[0], runs[0]['phases']).split(':')[1]}) | {key[1]} | "
                      + " | ".join(fmt([r[c] for r in sel]) for c in cols) + " |")
    (out / "summary.md").write_text("\n".join(md) + "\n")

    Gmean = [np.mean([Gs[s, ep] for s in seeds], 0) for ep, _ in ends]
    LW = [float(np.mean([at[s, ep]["L_W"] for s in seeds])) for ep, _ in ends]
    (out / "structure.svg").write_text(svg(ends, Gmean, LW, len(seeds)), encoding="utf-8")
    print(f"wrote {out}/snapshots.csv, summary.md, structure.svg" + (", eval.csv" if evals else ""))


if __name__ == "__main__":
    main()
