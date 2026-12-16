#!/bin/zsh
# After the Addendum-4 chain: the Addendum-5 and Addendum-6 grids, then the realistic-mode deployment runs, which
# measure time and so must run on an otherwise idle machine. Resumable: finished grid runs are skipped.
cd "$(dirname "$0")/.."
until grep -q A4_DONE logs/a4_chain.log 2>/dev/null; do sleep 60; done
echo "start a5_ood $(date +%H:%M)"
python3 -I scripts/run_a5.py a5_ood --workers 9 > logs/a5_ood.log 2>&1
echo "finished a5_ood $(date +%H:%M) $(tail -1 logs/a5_ood.log)"
echo A5_DONE
echo "start a6_attackroot $(date +%H:%M)"
python3 -I scripts/run_a6.py a6_attackroot --workers 9 > logs/a6_attackroot.log 2>&1
echo "finished a6_attackroot $(date +%H:%M) $(tail -1 logs/a6_attackroot.log)"
echo A6_DONE
for ds in nbaiot iot23 ciciot medbiot; do
  for d in fedavg median; do
    echo "deploy real $ds $d $(date +%H:%M)"
    python3 -I scripts/deploy_fl.py --dataset $ds --task binary --defense $d --seed 410 --hosts 5 --mode real > logs/deploy_real_${ds}_${d}.log 2>&1
  done
done
echo DEPLOY_REAL_DONE
