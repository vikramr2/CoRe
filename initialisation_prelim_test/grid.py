"""Initialisation prelim test, ablation grid: each sub-task trained alone from a fresh network, over the initial
modularity (--p-cross), A's sub-division (--a-split) and the latents (--latents). Run from the repo root:
  python -m initialisation_prelim_test.grid run [--workers N] [--seeds 0 1 2 3 4] [--only SUBSTRING]
    -> results/grid/<group>/s<seed>.npz, .json, eval_s<seed>.json, s<seed>.log (resumable: finished runs are skipped,
       interrupted ones resume from their checkpoint)
  python -m initialisation_prelim_test.grid summarize
    -> results/grid/summary.md, summary.csv, contrasts.csv, boxplots.png / .svg
Groups <task>_px<p>_a<k>_<lat|noL>:
  task     R (Discrete(4), wall), L (Discrete(7), wall), mix (Discrete(7), no wall): 4, 7 and 7 actions; 200, 200 and
           400 episodes (snapshots every 50, 50, 100), as the phases of run.py but each from a fresh network
  p        --p-cross 0.5 (no planted communities: = the within-community 0.5), 0.25, 0.005 (nearly sealed)
  k        --a-split 1 (A one community) or 3 (A = none / L / R communities, wired with the same p_cross)
  lat/noL  --latents 2 (L1, L2) or 0
Every run is model v4, flow engine, dynamic regime (lambda 0.05). After training, the final network is tested frozen on
its own task (50 episodes). 3 tasks x 3 p x 2 k x 2 latents = 36 groups x 5 seeds = 180 runs.
Summary per group: the episodes to criterion T25 / T50 / T75 (the first episode at which the 20-episode mean return
reaches 25 / 50 / 75 % of max_steps; never = the phase length + 1), solved (T50 reached), the last-50 training return,
the frozen return and time in band, and the final structure (L_W, A_LR, weight between A's parts, into C).
Contrasts (two-sided Mann-Whitney, 5 vs 5 seeds; smallest possible p 0.0079): a3 vs a1 and noL vs lat at each task and
p; Kruskal-Wallis across the three p at each task, split and latents."""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
from scipy.stats import kruskal, mannwhitneyu

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
GRID = HERE / "results" / "grid"
TASKS = {"R": (200, 50), "L": (200, 50), "mix": (400, 100)}
PX = (0.5, 0.25, 0.005)
SPLITS = (1, 3)
LATS = (2, 0)
FRACS = (0.25, 0.5, 0.75)
WIN = 20
ENGINE_ARGS = []  # set by --engine / --relu-theta (main)
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                            "NUMBA_NUM_THREADS")}


def group(task, px, k, lat):
    return f"{task}_px{px:g}_a{k}_{'lat' if lat else 'noL'}"


def groups():
    return [(task, px, k, lat) for task in TASKS for px in PX for k in SPLITS for lat in LATS]


def job(task, px, k, lat, seed):
    """Train then evaluate one run (subprocesses with single-threaded BLAS); skips the parts already done."""
    d = GRID / group(task, px, k, lat)
    d.mkdir(parents=True, exist_ok=True)
    n, every = TASKS[task]
    env = os.environ | THREADS
    t0 = time.time()
    with open(d / f"s{seed}.log", "a") as log:
        if not (d / f"s{seed}.npz").exists():
            subprocess.run([sys.executable, "-m", "initialisation_prelim_test.run", "train", "--seed", str(seed),
                            "--phases", f"{task}:{n}:{every}", "--p-cross", str(px), "--a-split", str(k),
                            "--latents", str(lat), *ENGINE_ARGS, "--out", str(d)], cwd=ROOT, env=env, stdout=log,
                           stderr=log, check=True)
        if not (d / f"eval_s{seed}.json").exists():
            subprocess.run([sys.executable, "-m", "initialisation_prelim_test.run", "eval", "--model",
                            str(d / f"s{seed}.npz"), "--plan", f"{n}:{task}"], cwd=ROOT, env=env, stdout=log,
                           stderr=log, check=True)
    return d.name, seed, (time.time() - t0) / 60


def run(a):
    jobs = [(*g, s) for g in groups() for s in a.seeds if not a.only or a.only in group(*g)]
    jobs.sort(key=lambda j: ({"mix": 0, "R": 1, "L": 2}[j[0]], j[4]))  # longest phases first
    todo = [j for j in jobs if not (GRID / group(*j[:4]) / f"eval_s{j[4]}.json").exists()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to go on {a.workers} workers", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, *j): j for j in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                g, s, mins = f.result()
                print(f"[{i}/{len(todo)}] {g} s{s} done in {mins:.1f} min", flush=True)
            except subprocess.CalledProcessError as e:
                j = futs[f]
                print(f"[{i}/{len(todo)}] {group(*j[:4])} s{j[4]} FAILED ({e}); see its .log", flush=True)


# ------------------------------------------------------------------ summary

def to_criterion(returns, max_steps, frac):
    r = np.asarray(returns, float)
    if len(r) < WIN:
        return None
    hit = np.flatnonzero(np.convolve(r, np.ones(WIN) / WIN, "valid") >= frac * max_steps)
    return int(hit[0] + WIN) if len(hit) else None


def structure(path):
    """Final-snapshot structure: L_W, the shares into C and between A's parts, and A_LR."""
    from experiments.structure import walk_L
    from models.basic import block_shares

    from .analysis import groups as node_groups
    z = np.load(path, allow_pickle=False)
    last = max(int(k[4:]) for k in z.files if k.startswith("W_ep"))
    W, m, roles = z[f"W_ep{last}"].astype(float), z["m"], z["roles"].astype(str)
    g = node_groups(m, roles)
    H = np.eye(7)[g]
    G = (H.T @ W @ H / W.sum())[4:, 4:]
    bs = block_shares(W, m, roles)
    out = dict(L_W=walk_L(W, m, len(roles)), into_C=bs["->C"], A_parts=bs["A<->A"],
               A_LR=float((G[1, 2] + G[2, 1]) / G.sum()))
    if (roles == "L").any():  # latent -> action preference and output share, at the start and the end
        for tag, Wt in (("", W), ("0", z["W_ep0"].astype(float))):
            F = H.T @ Wt @ H  # [to group, from group]: 0 C-, 1 C+, 2 L1, 3 L2, 4 A-none, 5 A-L, 6 A-R
            for i, lk in ((2, "L1"), (3, "L2")):
                out[f"pref{tag}_{lk}"] = float((F[6, i] - F[5, i]) / max(F[5, i] + F[6, i], 1e-300))
                out[f"toA{tag}_{lk}"] = float(F[4:, i].sum() / max(F[:, i].sum(), 1e-300))
    return out


def collect():
    rows = []
    for task, px, k, lat in groups():
        d = GRID / group(task, px, k, lat)
        for f in sorted(d.glob("s*.json")):
            if f.name.startswith("eval_"):
                continue
            seed = int(f.stem[1:])
            r = json.loads(f.read_text())
            n, ms = len(r["returns"]), r.get("max_steps", 2000)
            row = dict(group=d.name, task=task, p_cross=px, a_split=k, latents=lat, seed=seed,
                       train_last50=float(np.mean(r["returns"][-50:])))
            for fr in FRACS:
                t = to_criterion(r["returns"], ms, fr)
                row[f"T{int(fr * 100)}"] = n + 1 if t is None else t
                row[f"T{int(fr * 100)}_reached"] = t is not None
            ev = d / f"eval_s{seed}.json"
            if ev.exists():
                e = json.loads(ev.read_text())["results"][0]
                row.update(frozen=e["mean"], in_band=float(np.mean([x["in_band"] for x in e["episodes"]])))
            if (d / f"s{seed}.npz").exists():
                row.update(structure(d / f"s{seed}.npz"))
            rows.append(row)
    return rows


def fmt(x):
    x = np.asarray(x, float)
    return f"{x.mean():.1f} ± {x.std():.1f}" if len(x) else "–"


def mw(a, b):
    return float(mannwhitneyu(a, b).pvalue) if len(a) > 1 and len(b) > 1 and len(set(a) | set(b)) > 1 else float("nan")


def summarize(a):
    rows = collect()
    assert rows, f"no finished runs under {GRID}"
    with open(GRID / "summary.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    md = ["# Initialisation prelim test: ablation grid", "",
          "Each sub-task trained alone from a fresh network (model v4, flow, dynamic regime). T25 / T50 / T75: "
          "episodes until the 20-episode mean return first reaches 25 / 50 / 75 % of max_steps, mean ± sd (ddof 0) "
          "over the runs that reach it [count]; median counts the others as the phase length + 1. Solved = T50 "
          "reached. Returns: "
          "last-50 training mean and the frozen test (50 episodes), mean ± sd over seeds. Structure at the final "
          "snapshot.", ""]
    for task in TASKS:
        md += [f"## {task} ({'4' if task == 'R' else '7'} actions, {TASKS[task][0]} episodes)", "",
               "| p_cross | A | latents | n | solved | T25 | T50 (median) | T75 | train last 50 | frozen | in band | "
               "L_W | A_LR | A parts | into C |", "| --- " * 15 + "|"]
        for _, px, k, lat in [g for g in groups() if g[0] == task]:
            sel = by.get(group(task, px, k, lat), [])
            if not sel:
                continue
            cells = []
            for fr in FRACS:
                hit = [r[f"T{int(fr * 100)}"] for r in sel if r[f"T{int(fr * 100)}_reached"]]
                c = f"{fmt(hit)} [{len(hit)}]"
                if fr == 0.5:
                    c += f" ({np.median([r['T50'] for r in sel]):.0f})"
                cells.append(c)
            def g(key, sel=sel, scale=1.0):
                return fmt([scale * r[key] for r in sel if key in r])
            md.append(f"| {px:g} | {'one' if k == 1 else 'none/L/R'} | {'L1, L2' if lat else 'none'} | {len(sel)} | "
                      f"{sum(r['T50_reached'] for r in sel)}/{len(sel)} | " + " | ".join(cells)
                      + f" | {g('train_last50')} | {g('frozen')} | {g('in_band', scale=100.0)}%"
                      + "".join(f" | {np.mean([r[x] for r in sel if x in r]):.3f}" for x in ("L_W", "A_LR", "A_parts",
                                                                                         "into_C")) + " |")
        md.append("")
    md += latent_section(by)
    con = []
    for task in TASKS:
        for px in PX:
            for lat in LATS:
                a1, a3 = by.get(group(task, px, 1, lat), []), by.get(group(task, px, 3, lat), [])
                con.append(dict(task=task, contrast=f"A none/L/R vs one (px {px:g}, {'lat' if lat else 'noL'})",
                                **_pair(a3, a1)))
            for k in SPLITS:
                l2, l0 = by.get(group(task, px, k, 2), []), by.get(group(task, px, k, 0), [])
                con.append(dict(task=task, contrast=f"no latents vs latents (px {px:g}, a{k})", **_pair(l0, l2)))
        for k in SPLITS:
            for lat in LATS:
                sets = [by.get(group(task, px, k, lat), []) for px in PX]
                if len(sets) > 1 and all(len(x) > 1 for x in sets):
                    con.append(dict(task=task, contrast=f"p_cross 0.5 / 0.25 / 0.005 (a{k}, {'lat' if lat else 'noL'})",
                                    **{f"p_{m}": _kw([[r[m] for r in x if m in r] for x in sets])
                                       for m in ("T50", "frozen")},
                                    means_T50=" / ".join(f"{np.mean([r['T50'] for r in x]):.0f}" for x in sets),
                                    means_frozen=" / ".join(f"{np.mean([r.get('frozen', np.nan) for r in x]):.0f}"
                                                            for x in sets)))
    with open(GRID / "contrasts.csv", "w", newline="") as f:
        keys = sorted({k for c in con for k in c}, key=lambda k: ["task", "contrast"].index(k) if k in
                      ("task", "contrast") else 2)
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(con)
    md += ["## Contrasts", "", "Two-sided Mann–Whitney on T50 (unsolved = phase length + 1) and the frozen return "
           "(first group minus second: Δ of the means); Kruskal–Wallis across the three p_cross. Uncorrected p "
           "(36 + 12 tests per task family); with 5 vs 5 seeds the smallest possible MW p is 0.0079.", "",
           "| task | contrast | Δ T50 | p T50 | Δ frozen | p frozen |", "| --- | --- | --- | --- | --- | --- |"]
    for c in con:
        if "dT50" in c:
            nan = float("nan")
            md.append(f"| {c['task']} | {c['contrast']} | {c['dT50']:+.1f} | {c['p_T50']:.3g} | "
                      f"{c.get('dfrozen', nan):+.1f} | {c.get('p_frozen', nan):.3g} |")
        elif "p_T50" in c:
            md.append(f"| {c['task']} | {c['contrast']} | {c['means_T50']} | {c['p_T50']:.3g} | {c['means_frozen']} | "
                      f"{c['p_frozen']:.3g} |")
    (GRID / "summary.md").write_text("\n".join(md) + "\n")
    boxplots(by)
    print(f"wrote {GRID}/summary.md, summary.csv, contrasts.csv, boxplots.png, boxplots.svg")


def latent_section(by):
    """Latent -> action table (runs with latents): pref = (to A-R - to A-L) / (to A-L + A-R) per latent, at episode 0
    and at the end; 'opposite' counts runs whose L1 and L2 end with preferences of opposite sign; toA = share of the
    latents' outgoing weight that goes to A."""
    md = ["## Latents → actions", "",
          "pref_Lk = (weight Lk → A-R − Lk → A-L) / (Lk → A-L + Lk → A-R); |pref| mean over L1, L2 and seeds at "
          "episode 0 → end; opposite: runs whose L1 and L2 end with preferences of opposite sign; to A: share of the "
          "latents' outgoing weight that goes to A (start → end).", "",
          "| task | p_cross | A | n | pref L1 (end, per seed) | pref L2 (end, per seed) | \\|pref\\| start → end | "
          "opposite | to A start → end |", "| --- " * 9 + "|"]
    for task, px, k, lat in groups():
        sel = [r for r in by.get(group(task, px, k, lat), []) if "pref_L1" in r]
        if not lat or not sel:
            continue
        ab = [np.mean([abs(r[f"pref{t}_L1"]), abs(r[f"pref{t}_L2"])]) for t in ("0", "") for r in sel]
        n = len(sel)
        md.append(f"| {task} | {px:g} | {'one' if k == 1 else 'none/L/R'} | {n} | "
                  + ", ".join(f"{r['pref_L1']:+.2f}" for r in sel) + " | "
                  + ", ".join(f"{r['pref_L2']:+.2f}" for r in sel)
                  + f" | {np.mean(ab[:n]):.2f} → {np.mean(ab[n:]):.2f} | "
                  f"{sum(np.sign(r['pref_L1']) * np.sign(r['pref_L2']) < 0 for r in sel)}/{n} | "
                  f"{np.mean([(r['toA0_L1'] + r['toA0_L2']) / 2 for r in sel]):.3f} → "
                  f"{np.mean([(r['toA_L1'] + r['toA_L2']) / 2 for r in sel]):.3f} |")
    return md + [""]


def _pair(x, y):
    if len(x) < 2 or len(y) < 2:
        return {}
    out = {}
    for m in ("T50", "frozen"):
        a, b = [r[m] for r in x if m in r], [r[m] for r in y if m in r]
        if a and b:
            out[f"d{m}"], out[f"p_{m}"] = float(np.mean(a) - np.mean(b)), mw(a, b)
    return out


def _kw(samples):
    flat = [v for s in samples for v in s]
    return float(kruskal(*samples).pvalue) if len(set(flat)) > 1 else float("nan")


def boxplots(by):
    """Box plots: frozen return (top) and T50 (bottom) per task (columns), grouped by p_cross; colour = A split
    (blue one community, orange none/L/R), solid = with latents, light hatched = without; seeds as dots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    col = {1: "#2a78d6", 3: "#eb6834"}
    variants = [(k, lat) for k in SPLITS for lat in LATS]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.2), facecolor=surf)
    for c, task in enumerate(TASKS):
        n = TASKS[task][0]
        for r_, (metric, ylab) in enumerate((("frozen", "frozen return (50 episodes)"),
                                             ("T50", f"episodes to 50% criterion (≤ {n}; {n + 1} = never)"))):
            ax = axs[r_, c]
            ax.set_facecolor(surf)
            for gi, px in enumerate(PX):
                for vi, (k, lat) in enumerate(variants):
                    vals = [r[metric] for r in by.get(group(task, px, k, lat), []) if metric in r]
                    if not vals:
                        continue
                    x = gi * 5 + vi
                    b = ax.boxplot([vals], positions=[x], widths=0.7, patch_artist=True, showfliers=False,
                                   medianprops=dict(color=ink, lw=1.5), whiskerprops=dict(color=muted),
                                   capprops=dict(color=muted))
                    for p in b["boxes"]:
                        p.set(facecolor=col[k] if lat else surf, edgecolor=col[k], lw=1.5,
                              hatch=None if lat else "///")
                    jit = np.linspace(-0.18, 0.18, len(vals))
                    ax.scatter(x + jit, vals, s=14, color=ink if lat else col[k], zorder=3, lw=0)
            ax.set_xticks([gi * 5 + 1.5 for gi in range(len(PX))], [f"p_cross {px:g}" for px in PX], color=muted)
            ax.tick_params(colors=muted)
            ax.grid(axis="y", color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(grid)
            if r_ == 0:
                ax.set_title(f"{task}: {'4' if task == 'R' else '7'} actions, {'wall' if task != 'mix' else 'no wall'}",
                             color=ink, loc="left", fontsize=12, fontweight="bold")
            if c == 0:
                ax.set_ylabel(ylab, color=muted)
            else:
                ax.set_ylabel(ylab.split(" (")[0], color=muted)
    handles = [Patch(facecolor=col[k] if lat else surf, edgecolor=col[k], hatch=None if lat else "///",
                     label=f"A {'one community' if k == 1 else 'none / L / R'}, {'with' if lat else 'no'} latents")
               for k, lat in variants]
    fig.suptitle("Ablation grid: initial modularity × A sub-division × latents (one box = the seeds of one group)",
                 color=ink, x=0.01, ha="left", y=0.99, fontsize=13)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, frameon=False,
               labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for ext in ("png", "svg"):
        fig.savefig(GRID / f"boxplots.{ext}", dpi=160, facecolor=surf)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--only", default="", help="run only the groups whose name contains this (e.g. R_px0.25)")
    sm = sub.add_parser("summarize")
    for x in (r, sm):
        x.add_argument("--engine", choices=("flow", "relu"), default="flow",
                       help="relu: the threshold-linear engine (results/grid_relu<theta>...)")
        x.add_argument("--relu-theta", type=float, default=1.0)
        x.add_argument("--shaping-c", type=float, default=0.0,
                       help="> 0: potential-based angle shaping of this strength (results/grid..._shape<c>)")
        x.add_argument("--start", type=float, nargs=2, default=(50.0, 80.0), metavar=("LO", "HI"),
                       help="|theta0| range in degrees (results/grid..._start<lo>-<hi> when not 50 80)")
        x.add_argument("--route", choices=("std", "noCA"), default="std",
                       help="noCA: no controller -> action synapses, controller -> latents at 0.6; latents always on "
                            "(results/grid..._noCA)")
        x.add_argument("--exempt-la", action="store_true",
                       help="the map term also leaves latent -> action synapses alone (results/grid..._exLA)")
    a = ap.parse_args()
    global GRID, LATS
    name = "grid"
    if a.engine == "relu":
        name += f"_relu{a.relu_theta:g}"
        ENGINE_ARGS.extend(["--engine", "relu", "--relu-theta", str(a.relu_theta)])
    if a.shaping_c > 0:
        name += f"_shape{a.shaping_c:g}"
        ENGINE_ARGS.extend(["--shaping", "angle", "--shaping-c", str(a.shaping_c)])
    if tuple(a.start) != (50.0, 80.0):
        name += f"_start{a.start[0]:g}-{a.start[1]:g}"
        ENGINE_ARGS.extend(["--start", str(a.start[0]), str(a.start[1])])
    if a.route == "noCA":
        name += "_noCA"
        ENGINE_ARGS.extend(["--route", "noCA"])
        LATS = (2,)
    if a.exempt_la:
        name += "_exLA"
        ENGINE_ARGS.append("--exempt-la")
    GRID = HERE / "results" / name
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
