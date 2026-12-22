# Initialisation prelim test

**Status:** code ready (`stick_env.py`, `run.py`, `analysis.py`); full runs not yet done. Design by Himanshu, 2026-11-10.

![Task schematic](task_schematic.png)

## Environment: a pushed stick with an elastic wall (`stick_env.py`)

- **Stick:** uniform, 1 m long, 1 kg, on a fixed pivot at x = 0, with no cart.
  - θ is measured from vertical (θ < 0 means leaning left), and ω is the angular velocity.
  - Dynamics: I ω̇ = m g (l/2) sin θ ± F · ¾ l, with I = m l²/3.
  - Integrated by semi-implicit Euler with Δt = 0.02 s.
- **Push:** perpendicular to the stick, at ¾ of its length, at one of three strengths:

  | Strength | Force | What it can do |
  |---|---|---|
  | weak | 3 N | holds the stick up to about 27° from upright |
  | medium | 6 N | holds it up to about 66° |
  | strong | 12 N | lifts it from flat |

  A single fixed 10 N push like CartPole's would just bounce the stick off the elastic wall.
- **Wall (R and L phases only):** exactly vertical at x = 0, and elastic: when the stick crosses it, θ → −θ and ω → −ω.
- **Stone:** dropped at x = 0 with probability 0.01 per step, which is one every 2 s on average.
  - Each hit kicks ω away from upright by U(0.5, 2) rad/s.
  - Because the stones keep coming, holding the stick upright never ends the task.
- **Start:** |θ₀| between 50° and 80° on the episode's side, with ω₀ ∈ [−1, 1] rad/s.
- **Reward per step:** +1 if |θ| ≤ 5°, minus a push cost on every push anywhere: 0.0125 (weak), 0.025 (medium) or 0.05 (strong).
- **Episode ends:** when the stick falls flat (|θ| = 90°), or after 2,000 steps (40 s). Use `--max-steps 10000` for the full target length.
- **The task can be solved:** a hand-written PD controller using each phase's actions keeps the stick in the band 93% of the time in R and L, and 98% in mixed.
- **Baselines without learning:**
  - With no pushes, the stick falls in about 12 steps.
  - With random pushes it survives 75 steps in R and about 12 in L and mixed.
  - Pushing strong towards upright every step lasts about 600 steps but is in the band only 5–7% of the time.

## Phases (one network, trained in order)

Each phase continues from the previous phase's final W, critic and β.

| # | Phase | Wall | Start side | Actions | Episodes | Snapshot every |
|---|---|---|---|---|---|---|
| 1 | R | on | left | none, push R × 3 | 200 | 50 |
| 2 | L | on | right | none, L × 3, R × 3 (an R push drives the stick away from the wall) | 200 | 50 |
| 3 | mixed | off | random | none, L × 3, R × 3 | 400 | 100 |

## Network and readout

- **Model:** v4 on the flow engine, in the dynamic regime (map term λ = 0.05).
  - Run settings: `--rule emergent --td-norm 0.04 --p-cc 0 --beta-kappa 0.01 --beta-max 16 --eta 5`.
  - The TD reward is 0.1 × the environment reward.
- **Controller C:** a 12 × 12 grid of Gaussian receptive fields over (θ/90°, ω/8 rad/s), 144 neurons, no recurrence. The first 72 are tuned to θ < 0.
- **Latents:** L1 and L2, 16 neurons each.
- **Action community A:** 56 neurons, in 7 blocks of 8: none, then L weak / medium / strong, then R weak / medium / strong.
  - The map term and every structure metric treat A as one community.
  - The readout (the policy and the Eq. 4b task credit) changes by phase:

| Phase | Readout groups |
|---|---|
| R | none, then push weak / medium / strong. Each push level reads its L block and its R block together, 16 neurons. |
| L, mixed | none, L × 3, R × 3 |

## Running it (from the repo root, `conda activate map-stdp`)

Everything runs on the CPU, because the code is NumPy with no PyTorch, so MPS isn't used.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p logs
for s in 0 1 2 3 4; do python -m initialisation_prelim_test.run train --seed $s > logs/prelim_s$s.log 2>&1 & done; wait
for s in 0 1 2 3 4; do python -m initialisation_prelim_test.run eval --model initialisation_prelim_test/results/dynamic/s$s.npz > logs/prelim_ev_s$s.log 2>&1 & done; wait
python -m initialisation_prelim_test.analysis
```

- **Outputs:** everything goes to `initialisation_prelim_test/results/dynamic/`. That covers `s<seed>.npz` / `.json`, `eval_s<seed>.json`, and `analysis/` (`summary.md`, `snapshots.csv`, `eval.csv`, `structure.svg`).
- **Run time:**
  - Each step takes about 3 ms.
  - An episode that holds the stick for the full 2,000 steps takes about 6 s.
  - The worst case is about 80 min per seed. In a smoke test, the R phase was already holding the stick (a return of about 1,580) after 60 episodes.
- **Interruptions:** training checkpoints at every snapshot. Rerunning the same train command resumes it.
- **Other regimes:** `--lam 0` gives the partial regime and `--p-cross 0` the full one, each written to its own folder.

### Weaker initial community structure, and from-scratch controls

- **Weaker initial structure:** `--p-cross 0.25` or `--p-cross 0.5`.
  - Within-module wiring stays at 0.5, so 0.5 means no planted community structure at all.
  - Each setting writes to its own folder, `results/dynamic_px0.25` or `results/dynamic_px0.5`.
- **From-scratch controls:** a phase trained on its own from a fresh network. Comparing these with the same phase in
  the sequence measures whether the earlier phases speed up convergence. They go to folders like
  `results/dynamic_L-200-50` and `results/dynamic_mix-400-100`.

```bash
for px in 0.25 0.5; do for s in 0 1 2 3 4; do python -m initialisation_prelim_test.run train --seed $s --p-cross $px > logs/prelim_px${px}_s$s.log 2>&1 & done; wait; done
for ph in L:200:50 mix:400:100; do for s in 0 1 2 3 4; do python -m initialisation_prelim_test.run train --seed $s --phases $ph > logs/prelim_${ph%%:*}_s$s.log 2>&1 & done; wait; done
for d in initialisation_prelim_test/results/*/; do python -m initialisation_prelim_test.analysis $d; done
```

`analysis.py` reports, for each phase, the number of episodes until the 20-episode mean return first reaches 50% of
`max_steps`.

### Splitting A into sub-communities (`--a-split`)

By default A is one community, so the map term doesn't separate its none / L / R blocks. `--a-split` makes those
blocks communities of their own:

| `--a-split` | A's communities (neurons) | Folder suffix |
|---|---|---|
| 1 (default) | A (56) | none |
| 3 | none (8), L (24), R (24) | `_a3` |
| 7 | one per block, 8 each | `_a7` |

- **Wiring:** the parts are wired like every other community: 0.5 within a part, `--p-cross` between parts, and 0.3
  routing from C to each part.
- **What changes:** the map term now also pushes the parts apart.
- **What stays the same:** the readout (the 7 blocks and the per-phase grouping) is identical in every split, so the
  only difference is the community structure.

```bash
for s in 0 1 2 3 4; do python -m initialisation_prelim_test.run train --seed $s --a-split 3 > logs/prelim_a3_s$s.log 2>&1 & done; wait
for s in 0 1 2 3 4; do python -m initialisation_prelim_test.run eval --model initialisation_prelim_test/results/dynamic_a3/s$s.npz > logs/prelim_a3_ev_s$s.log 2>&1 & done; wait
python -m initialisation_prelim_test.analysis initialisation_prelim_test/results/dynamic_a3
```

## Ablation grid (`grid.py`)

![Ablation design](ablation_schematic.png)

Each sub-task is trained alone from a fresh network, over three factors:

| Factor | Levels |
|---|---|
| initial modularity, `--p-cross` | 0.5, 0.25, 0.005 |
| A's sub-division, `--a-split` | 1 (one community), 3 (none / L / R) |
| latents, `--latents` | 2 (L1, L2), 0 (none) |

- **Sub-tasks:** R (4 actions, 200 episodes), L (7 actions, 200 episodes) and mixed (7 actions, 400 episodes).
- **Size:** 36 groups × 5 seeds = 180 runs.
- **Per run:** train, then a frozen test on the run's own task (50 episodes).
- **Resumable:** finished runs are skipped, and interrupted runs resume from their checkpoint.

```bash
python -m initialisation_prelim_test.grid run --workers 8   # one worker per core
python -m initialisation_prelim_test.grid summarize         # results/grid/summary.md, contrasts.csv, boxplots.png/.svg
```

- **Convergence:** episodes to the 25 / 50 / 75 % criterion; solved = the 50 % criterion reached.
- **Performance:** last-50 training return, the frozen return, and time in the band.
- **Structure:** L_W, A_LR, weight between A's parts, and weight into C.
- **Tests:** Mann–Whitney for A split and for latents; Kruskal–Wallis across p_cross.
- **Box plots:** one box per group (its seeds), with the frozen return and T50 for each task.
- **Time:** a run whose agent holds the stick for the full 2,000 steps per episode takes up to about 20 min of
  training (40 min for mixed) plus about 5 min for the frozen test. Runs that never learn finish in seconds.

## ReLU engine (`--engine relu`)

- **What it is:** the walk computed by threshold-linear neurons (`mapstdp/relu.py`) instead of the linear flow.
  - `--relu-theta` sets the threshold in units of α/N (default 1; 0 = the flow engine).
  - Neurons whose drive stays below the threshold are silent, so the flow becomes sparse.
- **Rule:** relu runs use rule v4. On the flow engine, the emergent rule is the same as v4 anyway.
- **Commands:**
  - one run: `python -m initialisation_prelim_test.run train --seed 0 --engine relu --relu-theta 1`
  - the whole grid: `python -m initialisation_prelim_test.grid run --engine relu --relu-theta 1`, then
    `grid summarize --engine relu --relu-theta 1`
- **Output:** the grid writes to `results/grid_relu1/`.
- **Speed:** about twice as slow per step as flow, because the fixed point takes about 60 iterations per frame.

## Frozen tests and analysis

- **Frozen tests:** plasticity off, 50 episodes each, using the tested phase's readout.
  - The network after R (episode 200) is tested on L only and on mixed.
  - The network after L (episode 400) is tested on mixed.
- **Analysis (`analysis.py`), at each phase end:**
  - weight structure across the 7 groups: C θ<0, C θ>0, L1, L2, A-none, A-L, A-R;
  - the share of A's internal weight between its L and R blocks;
  - side preferences into A-L and A-R;
  - walk metrics on left, right and all stick states: the map equation D, visit shares, and P(none / L / R);
  - changes between phase ends, with a paired Wilcoxon test over seeds;
  - the frozen-test table and the node-link figure.
