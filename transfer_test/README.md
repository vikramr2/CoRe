# Transfer test

**Status:** code ready (`envs.py`, `run.py`, `grid.py`, `analysis.py`); full runs not yet done. Design by Himanshu,
2026-11-11.

![Design schematic](design_schematic.png)

## Hypothesis

A network trained on CartPole forms the communities L1, L2, A1, A2 and the links between them. Train it on a new task
with the same number of actions (two). If the communities are an abstraction of "two actions", they should barely
change. The controller C is free to rewire, because the new task has different inputs.

## Phase 0: source networks

- **Task:** CartPole-v1 with CoRe's standard reward (−1 on failure).
- **Model:** model v4, flow engine, dynamic regime (λ = 0.05, p_cross 0.05).
  - Run settings: `--rule emergent --td-norm 0.04 --p-cc 0 --beta-kappa 0.01 --beta-max 16 --eta 5`.
  - Communities: C (36 neurons, the 6 × 6 (θ, θ̇) grid), L1, L2, A1, A2 (16 each). A1 is action 0 and A2 is action 1.
- **Length:** 5 seeds × 1,500 episodes, with W saved every 250.

## Phase 1: transfer

Every run lasts 1,000 episodes, with W saved every 100. It ends with a frozen test of 50 episodes (no learning).

| Arm | Starting network | Plasticity | Role |
|---|---|---|---|
| **T** | the source's final W and β | everything, map term on (λ 0.05) | the main test |
| **Toff** | source | everything, map term off (λ 0) | how much of the preservation comes from the map term |
| **sealed** | source | only C → L1/L2 synapses (all other weights frozen) | ceiling for pure reuse: only the input is rewired |
| **S** | fresh network, same seed (the source's own initialisation) | everything, λ 0.05 | from scratch: the structure the task builds by itself, and the transfer speed-up |
| **cont** | source | everything, λ 0.05, on CartPole-v1 itself | how much the structure drifts even on the same task |

What the transfer arms keep and reset:
- **Kept from the source:** W, the mask, the community labels and β.
- **Reset:** the critic (u = 0), the eligibility traces, the TD normaliser, and the adaptive-β running returns.
- **Episode counter:** also reset, so the task rate η/(1 + ep/300) restarts at η, exactly as in S.
- **Controller:** the 36 neurons keep their synapses. Only their receptive fields change, to a 6 × 6 grid over the new
  task's two variables (σ 0.4 on [−1, 1]², as in CartPole).

## New tasks (`envs.py`)

Each task has two actions: 0 pushes or applies torque one way, 1 the other way.

| Condition | Environment | Controller input | Reward | Episode |
|---|---|---|---|---|
| `cp_long_dense` / `_sparse` | CartPole-v1 with a pole twice as long and twice as heavy (half-length 1.0 m, 0.2 kg) | as CartPole | dense: 1 − \|θ\|/0.21 per step, −1 on failure · sparse: −1 on failure | 500 steps, fails at 12° or \|x\| > 2.4 |
| `cp_stones_dense` / `_sparse` | CartPole-v1 physics plus stones: probability 0.01 per step, θ̇ kicked away from upright by U(0.5, 1.5) rad/s | as CartPole | as above | as above |
| `stick_dense` / `_sparse` | the prelim's pushed stick: no wall, one push strength (6 N at ¾ length, left or right), start \|θ₀\| ≤ 3°, the prelim's stones (U(0.5, 2) rad/s, every 2 s on average) | (θ/12°, ω/3) | dense: 1 − \|θ\|/12° per step, −1 on failure · sparse: −1 on failure | 500 steps, fails at 12° |
| `pendulum_dense` | Pendulum-v1, torque ±2 only | (θ/π, θ̇/8) | Gymnasium's −(θ² + 0.1θ̇² + 0.001u²), divided by its maximum 16.27 | 200 steps |
| `acrobot_dense` | Acrobot-v1, torque ±1 only | (θ₁/π, θ₂/π), the joint angles | (h − 1)/2 ∈ [−1, 0], h = tip height in [−1, 1] | 500 steps, ends at the goal |
| `mountaincar_dense` | MountainCar-v0, push left / right only | ((x + 0.3)/0.9, v/0.07) | potential-based energy shaping Φ(s′) − Φ(s), Φ = mechanical energy scaled to [0, 1] between the valley floor and the flag at rest, +1 at the flag | 1,000 steps, ends at the flag |

Notes on the rewards:
- **Dense CartPole and stick rewards are in survival form** (changed on 2026-11-11). The first version was
  −|θ|/θ_fail per step with −1 more on failure, which made falling fast the best policy. 500 upright steps cost about
  −50 to −100, but an early fall costs about −1 to −3. A from-scratch agent on CartPole with stones shortened its
  episodes to about 10 steps, against 24 for a random policy.
- **Acrobot:** the reward is shifted below zero so that reaching the goal, which ends the episode, is never worse than
  staying up.
- **MountainCar:** Gymnasium's −1 per step carries no information about progress, so it is replaced by the shaping
  term.

Checks with hand-written controllers (30 episodes each):

| Task | Random policy | Hand-written controller |
|---|---|---|
| Long-pole CartPole | 34 steps | PD: 500 / 500 |
| CartPole + stones | 24 steps | PD: 467 / 500 (the stones matter but can be survived) |
| Stick | 18 steps | PD: 489 / 500 |
| Acrobot | reaches the goal in 1 of 30 | "torque with θ̇₂": reaches it in 86 steps |
| MountainCar | never reaches the flag in 1,000 steps | "push with v": reaches it in 126 steps |

Pendulum swing-up needs energy pumping with torque ±2.

## What "preserved" means (`analysis.py`)

Everything is measured on the L/A part (L1, L2, A1, A2 and the links among them), against each seed's source network.

- **Block-table distance:** B[b, a] is the mean outgoing weight share from community a to community b. The distance
  is ‖B_LA − B_LA(source)‖_F / ‖B_LA(source)‖_F, plotted against episode for every arm with the cont drift as the
  baseline.
- **Synapse-weight correlation:** with the source, over all L/A synapses and within each community.
- **Louvain communities:** found on the L/A subgraph (best of 10 seeds). NMI against the source's communities and
  against the intended L1, L2, A1, A2.
- **Latent → action links:** the four L → A weights, and whether each latent keeps its preferred action.
- **A1 ↔ A2 cross weight** and **L_W** (the map equation of W's own walk).
- **Performance:**
  - mean training return (area under the learning curve);
  - the last 100 episodes;
  - the frozen test (return, length, success).
- **Tests:**
  - Paired Wilcoxon by seed: T vs Toff, T vs sealed. With 5 pairs the smallest two-sided p is 0.0625.
  - Mann–Whitney: T vs S, and each arm's drift vs cont's.

## Running it (from the repo root, `conda activate map-stdp`)

The run is NumPy on the CPU. Each worker uses one thread.

```bash
mkdir -p logs
nohup python -m transfer_test.grid run --workers 8 > logs/transfer_grid.log 2>&1 &
tail -f logs/transfer_grid.log            # one line per finished job
python -m transfer_test.grid status       # done / in progress
python -m transfer_test.analysis          # any time; uses whatever has finished
```

- **Stage 1:** the 5 source networks and the 45 from-scratch (S) runs. S doesn't need a source.
- **Stage 2:** the other 140 transfer runs (9 conditions × T, Toff, sealed × 5 seeds, plus 5 cont).
- **Logs:** each job writes to `logs/transfer/<cond>_<arm>_s<seed>.log`.
- **Resuming:** rerunning the same command skips finished jobs and resumes interrupted ones from their last snapshot.
- **Subsets:** `--only stick_dense stick_sparse`, `--arms T S`, `--seeds 0 1`.
- **Single jobs:**
  - `python -m transfer_test.run source --seed 0`
  - `python -m transfer_test.run transfer --seed 0 --cond stick_dense --arm T`
- **Run time:**
  - About 2 ms per frame on one core.
  - Worst case: a source run takes about 25 min, and a 1,000-episode CartPole-style run that always reaches 500 steps
    takes about 17 min.
  - The 190 jobs total about 30–40 core-hours, so roughly 4–5 h with 8 workers.
- **Outputs:**
  - `transfer_test/results/source/s<seed>.{npz,json}`
  - `transfer_test/results/<cond>/<arm>/s<seed>.{npz,json}`
  - `transfer_test/results/analysis/`: `summary.md`, `runs.csv`, `snapshots.csv`, `drift.png`, `boxplots.png`,
    `blocks.png`

## JAX version

`jax_stdp/transfer.py` runs the same test with every run of a condition batched together, and writes the same files to
`transfer_test/results_jax/`. See `jax_stdp/README.md`.

```bash
python -m jax_stdp.check_transfer
python -m jax_stdp.transfer source
python -m jax_stdp.transfer run
python -m transfer_test.analysis --results transfer_test/results_jax
```

