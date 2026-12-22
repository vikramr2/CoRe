"""Transfer test: run every job with a pool of worker processes (README.md). Run from the repo root:
  python -m transfer_test.grid run [--workers 8] [--seeds 0 1 2 3 4] [--only COND ...] [--arms T Toff sealed S cont]
      stage 1: the 5 source networks and the from-scratch (S) runs; stage 2: every transfer job whose source exists.
      Finished jobs (result .json present) are skipped, interrupted ones resume from their checkpoint.
      Logs: logs/transfer/<cond>_<arm>_s<seed>.log
  python -m transfer_test.grid status
Jobs are ordered longest-first within each stage, so the pool drains evenly."""
import argparse
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from . import envs as E
from .run import RESULTS

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs" / "transfer"
TRANSFER_ARMS = ("T", "Toff", "sealed", "S")
COST = {"mountaincar": 5, "acrobot": 4, "cp": 3, "stick": 2, "pendulum": 1}  # rough relative run time (ordering)
ENV1 = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                         "NUMBA_NUM_THREADS")}


def done(cond, arm, seed):
    d = RESULTS / ("source" if arm == "source" else f"{cond}/{arm}")
    return (d / f"s{seed}.json").exists()


def jobs(seeds, conds, arms):
    src = [("cartpole", "source", s) for s in seeds]
    rest = [(c, a, s) for c in conds for a in arms if a in TRANSFER_ARMS for s in seeds]
    if "cont" in arms:
        rest += [("cartpole", "cont", s) for s in seeds]
    rest.sort(key=lambda j: -COST.get(j[0].split("_")[0], 3))
    return src, rest


def command(cond, arm, seed):
    if arm == "source":
        return [sys.executable, "-m", "transfer_test.run", "source", "--seed", str(seed)]
    return [sys.executable, "-m", "transfer_test.run", "transfer", "--seed", str(seed), "--cond", cond, "--arm", arm]


def launch(job):
    cond, arm, seed = job
    if done(*job):
        return job, 0, 0.0
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{cond}_{arm}_s{seed}.log"
    t0 = time.time()
    with open(log, "a") as f:
        rc = subprocess.call(command(*job), stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=os.environ | ENV1)
    dt = (time.time() - t0) / 60
    print(f"[{time.strftime('%H:%M:%S')}] {'ok ' if rc == 0 else 'FAILED'} {cond} {arm} s{seed} ({dt:.1f} min)"
          + ("" if rc == 0 else f" -> see {log}"), flush=True)
    return job, rc, dt


def run(a):
    src, rest = jobs(a.seeds, a.only or list(E.CONDS), a.arms)
    stage1 = src + [j for j in rest if j[1] == "S"]  # the sources, and the from-scratch runs that need none
    with ThreadPoolExecutor(a.workers) as pool:
        bad = [j for j, rc, _ in pool.map(launch, [j for j in stage1 if not done(*j)]) if rc]
        rest = [j for j in rest if j[1] != "S" and done("cartpole", "source", j[2])]
        print(f"stage 1 done ({len(bad)} failed); {sum(not done(*j) for j in rest)} transfer jobs to run", flush=True)
        bad += [j for j, rc, _ in pool.map(launch, [j for j in rest if not done(*j)]) if rc]
    print(f"all done; {len(bad)} failed: {bad}" if bad else "all done", flush=True)


def status(a):
    src, rest = jobs(a.seeds, a.only or list(E.CONDS), a.arms)
    for name, js in (("source", src), ("transfer", rest)):
        n = sum(done(*j) for j in js)
        running = [j for j in js if not done(*j) and (RESULTS / ("source" if j[1] == "source" else f"{j[0]}/{j[1]}")
                                                      / f"s{j[2]}.ckpt.npz").exists()]
        print(f"{name}: {n}/{len(js)} done, {len(running)} with a checkpoint (running or interrupted)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "status"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", nargs="+", choices=list(E.CONDS), default=None)
    ap.add_argument("--arms", nargs="+", choices=(*TRANSFER_ARMS, "cont"), default=[*TRANSFER_ARMS, "cont"])
    a = ap.parse_args()
    (run if a.cmd == "run" else status)(a)


if __name__ == "__main__":
    main()
