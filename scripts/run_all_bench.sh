#!/bin/bash
# Validation-split benchmark chain (order: sanity first, then the main grids).
cd "$(dirname "$0")/.."
for g in bench_iid bench_nc bench_main bench_evade bench_root bench_smax bench_arch bench_comm bench_prox; do
  python3 -I scripts/run_grid.py $g --workers 9 > logs/$g.log 2>&1
  echo "finished $g $(date +%H:%M)" >> logs/bench_chain.log
done
echo CHAIN_DONE >> logs/bench_chain.log
