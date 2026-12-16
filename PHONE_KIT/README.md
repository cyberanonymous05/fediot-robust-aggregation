# Phone benchmark kit (Android + Termux, about 5 minutes)

`device_bench.py` is the only file needed on the phone (Python + numpy only, no data, no root, no network after install).

1. Install Termux from F-Droid (https://f-droid.org/packages/com.termux/), not from the Play Store.
2. In Termux: `pkg update` then `pkg install python python-numpy`
3. Copy `device_bench.py` to the phone (e.g. into Downloads), then in Termux: `termux-setup-storage` (allow), `cp ~/storage/downloads/device_bench.py ~`
4. Phone idle: other apps closed, screen on, battery > 50%, no case, not in the sun. Note the phone model and Android version.
5. Run: `OMP_NUM_THREADS=1 python device_bench.py --name phone --out device_phone.json` (1-2 minutes, one CPU core)
6. Copy `device_phone.json` back to the computer; the measured file of the paper is `results/device/phone.json`.

The script only does arithmetic and writes its own result file. Stop it if the phone gets hot.

The federation with the phone in the loop uses `scripts/phone_client.py` on the phone and `scripts/phone_federation.py` on
the laptop (see the docstrings for the commands); its results are in `results/device_federation/`.
