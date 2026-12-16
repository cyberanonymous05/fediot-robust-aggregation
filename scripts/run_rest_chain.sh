#!/bin/zsh
# Replaces run_a4_chain.sh and run_a5a6_deploy_chain.sh from 2026-10-26 on: the same grids, reordered so that the
# grids behind the coverage and sharing hypotheses (a4_acs, a4_coverage, a4_oracle, a5_ood) finish before the large
# defense grids, plus re-runs of crashed runs after the DnC/FreqFed fix (docs/disclosures.md). The order changes no
# run. Resumable: finished runs are skipped. Usage: nohup zsh scripts/run_rest_chain.sh &
# Single-threaded OpenBLAS: with nine workers on ten cores its thread pool made numpy linear algebra up to ~1,300 times
# slower; finished runs re-executed single-threaded were bitwise identical (results/tables/threads1_*.json).
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$(dirname "$0")/.."
echo "restart a4_attacks single-threaded $(date +%H:%M)" >> logs/a4_chain.log
python3 -I scripts/run_a4.py a4_attacks --workers 9 > logs/a4_attacks_2.log 2>&1
echo "finished a4_attacks $(date +%H:%M) $(tail -1 logs/a4_attacks_2.log)" >> logs/a4_chain.log
rerun() {
  python3 -I scripts/rerun_failed.py $1 --workers 9 > logs/rerun_$1.log 2>&1
  echo "rerun $1 $(date +%H:%M) $(head -1 logs/rerun_$1.log)" >> logs/a4_chain.log
}
rerun a4_attacks
for g in a4_acs a4_coverage a4_oracle; do
  echo "start $g $(date +%H:%M)" >> logs/a4_chain.log
  python3 -I scripts/run_a4.py $g --workers 9 > logs/$g.log 2>&1
  echo "finished $g $(date +%H:%M) $(tail -1 logs/$g.log)" >> logs/a4_chain.log
  rerun $g
done
echo "start a5_ood $(date +%H:%M)" >> logs/a5a6_chain.log
python3 -I scripts/run_a5.py a5_ood --workers 9 > logs/a5_ood.log 2>&1
echo "finished a5_ood $(date +%H:%M) $(tail -1 logs/a5_ood.log)" >> logs/a5a6_chain.log
echo A5_DONE >> logs/a5a6_chain.log
echo "start a6_attackroot $(date +%H:%M)" >> logs/a5a6_chain.log
python3 -I scripts/run_a6.py a6_attackroot --workers 9 > logs/a6_attackroot.log 2>&1
echo "finished a6_attackroot $(date +%H:%M) $(tail -1 logs/a6_attackroot.log)" >> logs/a5a6_chain.log
echo A6_DONE >> logs/a5a6_chain.log
for g in a4_fld a4_defenses; do
  echo "start $g $(date +%H:%M)" >> logs/a4_chain.log
  python3 -I scripts/run_a4.py $g --workers 9 > logs/$g.log 2>&1
  echo "finished $g $(date +%H:%M) $(tail -1 logs/$g.log)" >> logs/a4_chain.log
  rerun $g
done
echo A4_DONE >> logs/a4_chain.log
for ds in nbaiot iot23 ciciot medbiot; do
  for d in fedavg median; do
    echo "deploy real $ds $d $(date +%H:%M)" >> logs/a5a6_chain.log
    python3 -I scripts/deploy_fl.py --dataset $ds --task binary --defense $d --seed 410 --hosts 5 --mode real > logs/deploy_real_${ds}_${d}.log 2>&1
  done
done
echo DEPLOY_REAL_DONE >> logs/a5a6_chain.log
