#!/bin/zsh
# Addendum-4 test grids, in order of how much each one decides. Resumable: finished runs are skipped.
cd "$(dirname "$0")/.."
for g in a4_medbiot a4_attacks a4_acs a4_coverage a4_fld a4_oracle a4_defenses; do
  echo "start $g $(date +%H:%M)"
  python3 -I scripts/run_a4.py $g --workers 9 > logs/$g.log 2>&1
  echo "finished $g $(date +%H:%M) $(tail -1 logs/$g.log)"
done
echo A4_DONE
