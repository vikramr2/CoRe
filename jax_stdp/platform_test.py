"""Quick backend test: a 5-run R batch (300-step cap, 40 episodes) on one JAX backend, with its wall time.
  python -m jax_stdp.platform_test METAL     # Apple GPU (jax-metal; the backend name is upper case)
  python -m jax_stdp.platform_test cpu"""
import sys
import time

import jax

jax.config.update("jax_platforms", sys.argv[1] if len(sys.argv) > 1 else "cpu")

from .agent import Hyper, run_batch  # noqa: E402

print("devices:", jax.devices(), flush=True)
hp = Hyper(max_steps=300, shaping_c=20.0, start=(10.0, 20.0))
t = time.perf_counter()
tr, ev, _ = run_batch("R", [(0.25, 1, 2, s) for s in range(5)], hp, n_ep=40, every=20, eval_episodes=5,
                      log=lambda m: None)
print(f"OK on {jax.devices()[0].platform}: last-10 returns {tr['returns'][:, -10:].mean(1).round(1)}, "
      f"{int(tr['frames'].sum())} frames in {time.perf_counter() - t:.0f} s")
