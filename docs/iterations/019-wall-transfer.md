# Iteration 019: side transfer with a reflecting centre wall (Proposal)

Status: code ready, runs not yet made. Branch `theoretical_approach`.

## Question

The dynamic regime (map term on) learns on a task that only ever needs one push direction. Does the structure it
learns there carry over, or get rewritten, when it is trained next on the mirror-image task and then on standard
CartPole? And how does each intermediate network do on a task it has not seen?

## Design (user decisions, 2026-11-10)

- **Environment** (`tasks.CartPoleWall`, gym ids `CartPoleWall{R,L,Mix}-v0`): CartPole-v1 with an elastic wall at
  x = 0. After a step that crosses it, x → −x and ẋ → −ẋ (the pole is unchanged).
  - In an **R** episode the cart starts at x₀ ~ −U(0.2, 1.2) (on the left half), so only rightward pushes reach the
    centre line. **L** is the mirror image, and **mix** draws R or L 50/50 per episode.
  - Every draw comes from the environment's own `np_random`. Termination, reward and the 500-step limit are
    CartPole-v1's.
- **Encoder** `xgrid`: 6 × 6 × 4 conjunctive Gaussian RFs over (x/2.4, θ/0.21, θ̇/3.5), with σ equal to the grid
  spacing per dimension. That gives 144 controller neurons, x-major, so the first 72 are tuned to x < 0. The M2
  CartPole encoder sees only θ and θ̇, so it could not tell the two sides apart.
- **Network** (task `CartPoleX1A`, kept out of `TASKS` so registry-wide loops are untouched): C 144, L 16 + 16, and
  **one action community A of 32 neurons**.
  - The policy (Eq. 1d / 1e), the race groups and the Eq. 4b task credit act on A's halves: the first 16 are left
    and the last 16 are right. This is `Agent`'s readout partition (`mr`, `rroles`, `Kr`).
  - The walk, the map term (Eq. 4), the homeostasis and every structure metric act on the four communities C, L1,
    L2, A.
  - Without `a_split` the readout partition *is* the community partition (the same objects). The golden fingerprints
    are bit-identical to HEAD in the same environment.
  - Restricted to the flow backend with the v4 task path and no entropy term.
- **Model**: v4 flow, dynamic regime: `--rule emergent --td-norm 0.04 --p-cc 0 --beta-kappa 0.01 --beta-max 16 --eta 5
  --lam 0.05`. Use `--lam 0` for partial and `--p-cross 0` for full.
- **Schedule** (one agent through all phases, each continuing from the previous phase's final W, critic, β and
  annealed task rate): R × 200 (snapshot every 50), then L × 200 (every 50), then standard CartPole-v1 × 400 (every
  100). Every snapshot also stores β and runs `evaluate()` and `diagnostics()` on the standard held-out stimuli. The
  run checkpoints at every snapshot and resumes.
- **Frozen evaluations** (plasticity off, 50 episodes):
  - network after R (episode 200): on L only, and on standard CartPole;
  - network after L (episode 400): on standard CartPole.

  Per episode they record the return, length, bounces, the fraction of right actions, the mean P(right), the walk's
  visit shares of C, L1, L2, A-left, A-right and the controller's x < 0 / x > 0 halves, and D of the visited frames.
  They also run `evaluate()`.
- **Analysis** (`experiments/wall_analysis.py`):
  - at every snapshot: L_W, the block shares, persistence per community, A's cross-half share, and each group's
    side preference into A;
  - per condition (R, L, standard random-policy stimuli): D, the visit shares and P(right);
  - phase-end tables with the change between ends (paired Wilcoxon, 5 seeds);
  - `structure.svg`, a node-link figure of the six groups (C−, C+, L1, L2, A-left, A-right) at each phase end and
    their changes.

For reference, emergent-v4's `CartPole_flow_dynamic` arms (standard CartPole, 20 seeds) average a return of 239 over
episodes 150–200, so 200 episodes per phase is enough for the flow agent to learn.

## Commands (campus cluster, from the repo root; `mkdir -p logs` first)

```bash
for s in 0 1 2 3 4; do
  sbatch --job-name=wall_s$s slurm/job.sbatch python -m experiments.wall_transfer train --seed $s
done
# after training (-> experiments/results/wall_transfer/dynamic/s<seed>.npz, .json)
for s in 0 1 2 3 4; do
  sbatch --job-name=wallev_s$s slurm/job.sbatch python -m experiments.wall_transfer eval \
    --model experiments/results/wall_transfer/dynamic/s$s.npz
done
python -m experiments.wall_analysis experiments/results/wall_transfer/dynamic   # login node is fine (~minutes)
```

A smoke test of all three steps took a few seconds: 2 seeds × 3 phases of 60 episodes on the flow engine, at about
2.6 ms per frame. A full 800-episode run is well under the 4 h limit even at 500 frames per episode.

## Results

Pending. The numbers will stay development results (in `experiments/results/`) unless the runs are moved into a
`reports/` study.
