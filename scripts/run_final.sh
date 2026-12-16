#!/bin/bash
# Frozen test-split chain. Run only after scripts/freeze.py has written docs/freeze_manifest.json.
cd "$(dirname "$0")/.."
test -f docs/freeze_manifest.json || { echo "not frozen"; exit 1; }
for g in final_iid final_root final_ctrl final_main final_evade; do
  python3 -I scripts/run_grid.py $g --workers 9 > logs/$g.log 2>&1
  echo "finished $g $(date +%H:%M)" >> logs/final_chain.log
done
echo FINAL_DONE >> logs/final_chain.log
