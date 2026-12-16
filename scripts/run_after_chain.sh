#!/bin/bash
cd "$(dirname "$0")/.."
until grep -q CHAIN_DONE logs/bench_chain.log 2>/dev/null; do sleep 30; done
python3 -I scripts/run_grid.py bench_bucket --workers 9 > logs/bench_bucket.log 2>&1
echo "finished bench_bucket $(date +%H:%M)" >> logs/bench_chain2.log
