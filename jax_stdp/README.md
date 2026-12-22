# jax_stdp: the flow engine and the stick task in JAX

A JAX re-implementation of the code path the initialisation prelim grid uses: model v4 on the flow engine (rule v4,
which is identical on flow to the emergent rule the NumPy grid runs) and the pushed stick with shaping and start
ranges. It runs many networks as one batch with `jit` + `vmap`. The NumPy code (`mapstdp/`, `models/`,
`initialisation_prelim_test/`) stays the reference.

| File | What it holds |
|---|---|
| `core.py` | jittable versions of `mapstdp.core`: flow, module stats, M*, the modulator (routing exempt), centring, clipping, the policy, the eligibility step, the structural and homeostasis updates |
| `stick.py` | the stick environment as pure functions: physics, stone, wall, shaping, start range, and the (θ, ω) encoder |
| `agent.py` | the per-frame step, in the NumPy agent's order. Per frame: pre-TD updates, env step, next frame on the pre-update W, critic, task term. Per episode end: adaptive β, records, W snapshots, reset. Also `run_batch`, which trains a batch and then runs the frozen test |
| `grid.py` | the ablation grid in batches of 15 runs (3 p_cross × 5 seeds per task, A split and latents), writing the NumPy grid's files so `initialisation_prelim_test.grid.summarize` reads them unchanged |
| `check.py` | the per-frame equivalence check against the NumPy agent |

## Install (in the `map-stdp` env)

```bash
pip install jax          # CPU; on Linux with an NVIDIA GPU: pip install "jax[cuda12]"
python -m jax_stdp.check # must print "jax_stdp check: OK"
```

**Apple-silicon GPU (Metal):** this needs care.

- `grid.py` runs on the CPU by default (`--platform cpu`), and `check.py` always uses the CPU because it needs
  float64.
- Apple's `jax-metal` plugin only works with the exact `jax` / `jaxlib` version it was built against.
- With `jax-metal` 0.1.1 and the current `jax` 0.10.2, the first array transfer fails: "default_memory_space is not
  supported" or "unknown attribute code ... StableHLO". To try Metal anyway, pin a matching older pair (for 0.1.1 that
  is the jax / jaxlib 0.4.3x series; see Apple's jax-metal page for the exact match), then run with
  `--platform metal` in float32.
- Expect unsupported-op errors: Apple marks the plugin experimental.

## Running the grid

```bash
python -m jax_stdp.grid run --shaping-c 20 --start 10 20
python -m jax_stdp.grid summarize --shaping-c 20 --start 10 20
```

- **Output:** `initialisation_prelim_test/results/grid_shape20_start10-20_jax/`, with the same layout as the NumPy
  grid: `s<seed>.json` / `.npz`, `eval_s<seed>.json`, then `summary.md`, `contrasts.csv` and `boxplots.png`.
- **Batches:** each (task, A split, latents) batch is 15 runs.
- **Resuming:** a finished batch is skipped. Resuming works per batch only; a batch interrupted midway restarts from
  scratch.

## Equivalence with NumPy

- **Per frame:** `check.py` starts the JAX agent and the NumPy agent from the same perturbed network state, in
  float64, and compares the walk, the critic features, the eligibility trace, W after the pre-TD updates, the TD
  error, W after the task update, and the critic weights. Across 9 states (R, mixed and L; A one community and split;
  with and without latents) the largest difference was about 2e-16.
- **Whole runs:** these match statistically, not draw for draw. JAX's random numbers (actions, environment, stones)
  differ from NumPy's. Initial networks are built by the NumPy agent, so they're the same for the same seed.
- **Small differences from the NumPy runs:**
  - The frozen test is done on the final network in the same batch.
  - Monitors and held-out diagnostics (`evaluate()`, `diagnostics()`) are not computed.
  - Default precision is float32.

## Speed

Measured on a 2-core cloud machine; your Mac has more cores, so expect better.

- **NumPy reference:** about 4.6 ms per frame, one run per core.
- **R, batch of 5, 500-step cap, 100 episodes:** 0.5 ms per run-frame, including compilation and the frozen test.
  - Learning matched the NumPy pilot: every seed reached the criterion by episode 20–22, returns about 472.
- **Mixed, batch of 10 (p-cross 0.25 and 0.5, 5 seeds each), shaping c = 20, starts at 10–20°, 2,000-step cap,
  400 episodes:** 3.6 M frames in 34 min, about 0.57 ms per run-frame.
  - NumPy needs about 2.3 h for the same runs on the same two cores.

A batch takes as long as its slowest run. Finished runs are dropped from the stepped batch once at most half of it is
still running.

The mixed batch reproduced the NumPy grid's pattern:
- **p-cross 0.25:** 4 of 5 seeds learned (episodes to criterion 127–327) and kept it.
- **p-cross 0.5:** 5 of 5 reached the criterion (episodes 90–233), but 4 of 5 had collapsed by the end. That's the
  same learn-then-collapse the NumPy runs show at p-cross 0.5.

## The transfer test (`transfer.py`, `transfer_envs.py`, `check_transfer.py`)

A port of `transfer_test/` with the same source networks, conditions, arms, frozen test and output files.

- **Environments (`transfer_envs.py`):** the source task and all 9 conditions as pure JAX functions. That covers the
  CartPole variants, the two-action stick, Pendulum, Acrobot with one RK4 step and MountainCar.
- **Batches:** every condition is one batch of 20 runs (T, Toff, sealed and S × 5 seeds). The sources are one batch of
  5 and cont is another batch of 5.
  - λ is set per run, so Toff (λ = 0) shares the batch.
  - Sealed runs put every weight outside controller → latent back after the pre-TD updates and after the task term,
    as `transfer_test.run.SealedAgent` does.

```bash
python -m jax_stdp.check_transfer                 # must print "jax_stdp transfer check: OK"
python -m jax_stdp.transfer source                # the 5 source networks (CartPole, 1500 episodes)
python -m jax_stdp.transfer run                   # the 9 condition batches, then cont
python -m jax_stdp.transfer run --only stick_dense stick_sparse   # a subset (split across processes)
python -m jax_stdp.transfer status
python -m transfer_test.analysis --results transfer_test/results_jax
```

- **Output:** `transfer_test/results_jax/`, in the layout of `transfer_test/results/`. `--source-dir DIR` starts the
  transfer arms from other source networks, for example the NumPy ones in `transfer_test/results/source`.
- **Equivalence (`check_transfer.py`, float64):**
  - **Environments:** stepping JAX from the NumPy environment's own state, with stones off, matches the NumPy step.
    The largest difference is 1e-7, from the float32 observations the NumPy rewards use.
  - **Agent:** one full `Batch.step` against the NumPy agent, for every condition and the arms T, Toff and sealed, agrees
    to 1e-16. That covers the walk, W, the trace, the critic and the TD normaliser.
  - **Sealed runs:** the frozen weights did not move at all.
  - **Whole runs:** these match statistically, since the random draws differ. On CartPole with stones (S arm, 300
    episodes), the mean episode length per 100 episodes is 203 / 212 / 208 in NumPy (seed 0) and 160–197 /
    190–250 / 168–258 over 5 JAX seeds.
- **Versions:** tested on jax 0.12 and jax 0.4.34 (the version that `jax-metal` needs).
- **Speed:** on 2 cloud cores, CartPole with stones (S arm, 5 seeds, 300 episodes, about 300,000 frames) took
  0.22 ms per run-frame, against 1.45 ms per frame for NumPy. Batches of 20 amortise better.
- **Resuming:** works per batch only. A batch interrupted midway restarts from the beginning.

