#!/bin/sh
# Raspberry Pi 5 measurements (descriptive; see docs/disclosures.md, 2026-12-15).
# (1) 6 federation runs: IoT-23 and MedBIoT x FedAvg x no attack x seeds 480-482, 100 rounds, the Pi hosting every 4-bit client.
# (2) energy and working memory per dataset on the Pi (pi_energy.py).
# Before: on the Pi, in ~/pi: OMP_NUM_THREADS=1 python3 pi_client.py --port 8766 --data phone_iot23.npz phone_medbiot.npz
# Usage: PI=<user>@<pi-ip> sh scripts/run_pi_federation.sh
# Crash rule: each run is retried once; if it fails again it is reported missing.
IP=${PI#*@}; OUT=results/device_federation_pi; mkdir -p $OUT; LOG=$OUT/run_log.txt
wlan() { ssh -o BatchMode=yes $PI 'cat /sys/class/net/wlan0/statistics/tx_bytes /sys/class/net/wlan0/statistics/rx_bytes' | tr '\n' ' '; }
for ds in iot23 medbiot; do for s in 480 481 482; do
  for try in 1 2; do
    b=$(wlan); t0=$(date +%s)
    if python3 -I scripts/pi_federation.py --phone-ip $IP --dataset $ds --defense fedavg --attack none --seed $s >> $LOG 2>&1; then
      echo "$ds $s try=$try tx0_rx0= $b tx1_rx1= $(wlan) seconds= $(( $(date +%s) - t0 ))" >> $OUT/wlan0_bytes.txt; break
    else echo "FAILED $ds $s try=$try" >> $LOG; [ $try = 2 ] && echo "MISSING $ds $s" >> $LOG; fi
  done
done; done
ssh $PI 'pkill -f pi_client.py' || true
IOT=2,4,5,6,7,11,13,18,23,25,26,27,28,31,32,35,39,40      # 4-bit clients of seed 480
MED=0,4,5,6,10,12,15,16,22,23,28,29,30,32,36,37
ssh $PI "cd ~/pi && OMP_NUM_THREADS=1 python3 pi_energy.py --data phone_iot23.npz --clients $IOT --out energy_iot23.json" >> $LOG 2>&1
ssh $PI "cd ~/pi && OMP_NUM_THREADS=1 python3 pi_energy.py --data phone_medbiot.npz --clients $MED --out energy_medbiot.json" >> $LOG 2>&1
scp -q $PI:pi/energy_iot23.json $PI:pi/energy_medbiot.json $OUT/
echo PI_DONE >> $LOG
