# Raspberry Pi kit

Measurements on a Raspberry Pi 5 (8 GB, Raspberry Pi OS Lite 64-bit, Python with numpy from apt, no fan or heatsink,
2.4 GHz Wi-Fi). Descriptive; protocol and outcome in `docs/disclosures_after_freeze.md` (2026-12-15 entries).
Results: `results/device_federation_pi/`.

Files that run on the Pi (copy both into `~/pi` together with the client data files `phone_iot23.npz` and `phone_medbiot.npz`,
which `python3 -I scripts/phone_federation.py --export iot23` and `--export medbiot` write to `results/device_federation/`):

- `pi_client.py`: the federation client; byte-identical to `scripts/phone_client.py`.
- `pi_energy.py`: energy and working memory of one local epoch. Power is read from the board's power-management IC
  (`vcgencmd pmic_read_adc`, sum of voltage x current over the reported rails) in alternating idle and busy phases; energy per
  epoch = (busy power - idle power) x median epoch time. The IC does not see regulator losses or the 5 V input rail, so the
  values are lower bounds. Working memory is the tracemalloc peak during one epoch.

On the Pi:

```
sudo apt update && sudo apt install -y python3-numpy
cd ~/pi && OMP_NUM_THREADS=1 python3 pi_client.py --port 8766 --data phone_iot23.npz phone_medbiot.npz
```

On the laptop, from the repository root (six federation runs, Wi-Fi byte counters before and after each run, then the
energy measurement on the Pi over SSH):

```
PI=<user>@<pi-ip> sh scripts/run_pi_federation.sh
```
