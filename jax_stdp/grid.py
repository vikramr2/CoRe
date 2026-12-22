"""The initialisation-prelim ablation grid on the JAX agent: same groups, phases, outputs and summary as
initialisation_prelim_test/grid.py, but every (task, A split, latents) batch of 3 p_cross x 5 seeds = 15 runs trains
together in one jitted vmap. Run from the repo root:
  python -m jax_stdp.grid run [--shaping-c 20 --start 10 20] [--seeds 0 1 2 3 4] [--x64] [--chunk 500]
  python -m jax_stdp.grid summarize [--shaping-c 20 --start 10 20]
    -> initialisation_prelim_test/results/<grid name>_jax/<group>/s<seed>.json, .npz, eval_s<seed>.json and the same
       summary.md / contrasts.csv / boxplots as the NumPy grid (initialisation_prelim_test.grid.summarize)
Resumable per batch: a batch whose runs all have eval files is skipped. Devices: CPU by default; a GPU through the
usual JAX install (CUDA wheels; on Apple silicon the experimental jax-metal plugin, float32 only, see README.md)."""
import argparse
import json
import pathlib
import time

import jax
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def grid_dir(a):
    name = "grid"
    if a.shaping_c > 0:
        name += f"_shape{a.shaping_c:g}"
    if tuple(a.start) != (50.0, 80.0):
        name += f"_start{a.start[0]:g}-{a.start[1]:g}"
    if a.route == "noCA":
        name += "_noCA"
    if a.exempt_la:
        name += "_exLA"
    return ROOT / "initialisation_prelim_test" / "results" / (name + "_jax")


def write(d, run, i, train, ev, built, hp, n_ep, every, task, minutes):
    """The NumPy grid's per-run files, so initialisation_prelim_test.grid.summarize reads them unchanged."""
    import dataclasses
    px, k, lat, seed = run
    cfg, ag, _ = built[i]
    d.mkdir(parents=True, exist_ok=True)
    env = dict(shaping="angle", shaping_c=hp.shaping_c, gamma=hp.shaping_gamma) if hp.shaping_c else {}
    if tuple(hp.start) != (50.0, 80.0):
        env["start"] = list(hp.start)
    n_snap = n_ep // every + 1
    snaps = {f"W_ep{j * every}": train["snaps"][i][j].astype(np.float64) for j in range(n_snap)}
    snaps |= {f"beta_ep{j * every}": np.asarray(train["betas"][i][j], float) for j in range(n_snap)}
    np.savez_compressed(d / f"s{seed}.npz", **snaps, mask=ag.mask, m=ag.m, roles=ag.roles, u=train["u"][i],
                        config=json.dumps(dataclasses.asdict(cfg)), phases=json.dumps([[task, n_ep, every]]),
                        max_steps=hp.max_steps, env=json.dumps(env))
    (d / f"s{seed}.json").write_text(json.dumps(dict(
        task=cfg.task, seed=seed, lam=hp.lam, p_cross=px, engine="jax", returns=train["returns"][i].tolist(),
        in_band=train["in_band"][i].tolist(), lengths=train["lengths"][i].tolist(), frames=int(train["frames"][i]),
        max_steps=hp.max_steps, env=env, phases=[[task, n_ep, every]], minutes=minutes)))
    eps = [dict(ret=float(r), length=int(n), in_band=float(b))
           for r, n, b in zip(ev["returns"][i], ev["lengths"][i], ev["in_band"][i])]
    (d / f"eval_s{seed}.json").write_text(json.dumps(dict(
        model=str(d / f"s{seed}.npz"), seed=seed, episodes=len(eps), engine="jax",
        results=[dict(network_episode=n_ep, condition=task, mean=float(np.mean([e["ret"] for e in eps])),
                      sd=float(np.std([e["ret"] for e in eps])), episodes=eps)])))


def run(a):
    from initialisation_prelim_test import grid as G

    from .agent import Hyper, run_batch
    out = grid_dir(a)
    hp = Hyper(shaping_c=a.shaping_c, start=tuple(a.start), max_steps=a.max_steps, route=a.route,
               routing="exempt_LA" if a.exempt_la else "exempt")
    if a.route == "noCA":
        G.LATS = (2,)  # the latents are A's only input
    dtype = jax.numpy.float64 if a.x64 else jax.numpy.float32
    print(f"JAX devices: {jax.devices()}; dtype {dtype.__name__}; output {out}", flush=True)
    for task in G.TASKS:
        n_ep, every = G.TASKS[task]
        for k in G.SPLITS:
            for lat in G.LATS:
                if a.only and a.only not in f"{task}_a{k}_{'lat' if lat else 'noL'}":
                    continue
                runs = [(px, k, lat, s) for px in G.PX for s in a.seeds]
                dirs = [out / G.group(task, px, k, lat) for px, *_ in runs]
                if all((d / f"eval_s{r[3]}.json").exists() for d, r in zip(dirs, runs)):
                    continue
                print(f"{task} a{k} {'lat' if lat else 'noL'}: {len(runs)} runs", flush=True)
                t0 = time.perf_counter()
                train, ev, built = run_batch(task, runs, hp, n_ep, every, chunk=a.chunk, dtype=dtype,
                                             log=lambda m: print(m, flush=True))
                mins = (time.perf_counter() - t0) / 60
                for i, (r, d) in enumerate(zip(runs, dirs)):
                    write(d, r, i, train, ev, built, hp, n_ep, every, task, mins)


def summarize(a):
    from initialisation_prelim_test import grid as G
    G.GRID = grid_dir(a)
    if a.route == "noCA":
        G.LATS = (2,)
    G.summarize(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    s = sub.add_parser("summarize")
    for x in (r, s):
        x.add_argument("--shaping-c", type=float, default=0.0)
        x.add_argument("--start", type=float, nargs=2, default=(50.0, 80.0), metavar=("LO", "HI"))
        x.add_argument("--route", choices=("std", "noCA"), default="std",
                       help="noCA: no controller -> action synapses, controller -> latents at 0.6 (latents always on; "
                            "results/<grid>_noCA_jax)")
        x.add_argument("--exempt-la", action="store_true",
                       help="the map term also leaves latent -> action synapses alone (results/<grid>..._exLA_jax)")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    r.add_argument("--max-steps", type=int, default=2000)
    r.add_argument("--chunk", type=int, default=500, help="frames per jitted call")
    r.add_argument("--only", default="",
                   help="only the batches named <task>_a<k>_<lat|noL> that contain this (e.g. mix_a1, R_, L_a3_noL), "
                        "to run several processes in parallel")
    r.add_argument("--x64", action="store_true", help="float64 (CPU / CUDA; not on Metal)")
    r.add_argument("--platform", choices=("cpu", "gpu", "metal", "auto"), default="cpu",
                   help="JAX backend (default cpu; metal needs a jax-metal build matching jax, see README.md)")
    a = ap.parse_args()
    if a.cmd == "run" and a.platform != "auto":
        jax.config.update("jax_platforms", {"gpu": "cuda", "metal": "METAL"}.get(a.platform, a.platform))
    if a.cmd == "run" and a.x64:
        jax.config.update("jax_enable_x64", True)
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
