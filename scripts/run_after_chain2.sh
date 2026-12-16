#!/bin/bash
cd "$(dirname "$0")/.."
until grep -q "finished bench_bucket" logs/bench_chain2.log 2>/dev/null; do sleep 30; done
python3 -I scripts/run_grid.py bench_nat --workers 9 > logs/bench_nat.log 2>&1
echo "finished bench_nat $(date +%H:%M)" >> logs/bench_chain2.log
