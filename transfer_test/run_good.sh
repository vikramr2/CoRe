#!/usr/bin/env bash
# Transfer test from strong source networks (run from the repo root, in the JAX env):
#   nohup bash transfer_test/run_good.sh > logs/good_main.log 2>&1 &
# 1. 20 CartPole source networks, 4000 episodes (4 processes x 5 seeds)
# 2. keep the 5 with the best frozen test (jax_stdp.transfer select)
# 3. every transfer arm on every condition from those 5 (one process per condition, plus cont)
# Each step starts only if the previous one produced its output. Logs: logs/good_*.log
set -u
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
OUT=transfer_test/results_jax_good
EPIS=${EPIS:-4000}
mkdir -p logs "$OUT/source"

echo "[$(date +%H:%M)] step 1: sources ($EPIS episodes)"
for g in "0 1 2 3 4" "5 6 7 8 9" "10 11 12 13 14" "15 16 17 18 19"; do
  # shellcheck disable=SC2086  # word splitting of $g into separate seeds is intended
  python -m jax_stdp.transfer source --seeds $g --episodes "$EPIS" --every 500 --out "$OUT" \
    > "logs/good_source_${g%% *}.log" 2>&1 &
done
wait
n=$(ls "$OUT"/source/s*.json 2>/dev/null | wc -l)
echo "[$(date +%H:%M)] step 1 done: $n source networks"
[ "$n" -gt 0 ] || { echo "no source networks; see logs/good_source_*.log"; exit 1; }

echo "[$(date +%H:%M)] step 2: select"
python -m jax_stdp.transfer select --out "$OUT" --top 5 || exit 1

echo "[$(date +%H:%M)] step 3: transfer"
SEL="$OUT/source/selected.json"
for c in cp_long_dense cp_long_sparse cp_stones_dense cp_stones_sparse stick_dense stick_sparse \
         pendulum_dense acrobot_dense mountaincar_dense; do
  python -m jax_stdp.transfer run --only "$c" --arms T Toff Tst Tstoff sealed S S2 \
    --seeds-file "$SEL" --out "$OUT" > "logs/good_$c.log" 2>&1 &
done
python -m jax_stdp.transfer run --arms cont --seeds-file "$SEL" --out "$OUT" > logs/good_cont.log 2>&1 &
wait
echo "[$(date +%H:%M)] step 3 done"
python -m jax_stdp.transfer status --seeds-file "$SEL" --out "$OUT"
