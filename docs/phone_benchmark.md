# Running the client-cost benchmark on an Android phone (about 5 minutes, no risk to the phone)

What it does: `scripts/device_bench.py` times one local training epoch of the study's small MLPs on random numbers, quantizes and bit-packs the update at 2, 4, 8 and 16 bits, and reports the payload size, peak memory and basic device information. It uses only Python and numpy, reads and writes nothing except its own result file, and uses one CPU core for a minute or two. It does not need root, does not touch your apps or files, and does not change any setting. The worst that can happen is that the phone gets slightly warm; stop it if it feels hot.

Steps (Android):
1. Install **Termux from F-Droid** (https://f-droid.org/packages/com.termux/). Do not use the Play Store version, it is outdated.
2. Open Termux and run: `pkg update` then `pkg install python python-numpy`
3. Get the script onto the phone. Either copy `scripts/device_bench.py` to the phone and run `termux-setup-storage` once (allow storage), then `cp ~/storage/downloads/device_bench.py ~`, or paste its contents with `nano device_bench.py`.
4. Make the phone idle: close other apps, screen on, battery above 50%, not in a case, not in the sun. Note the model name and Android version.
5. Run: `OMP_NUM_THREADS=1 python device_bench.py --name phone --out device_phone.json`
6. Send back `device_phone.json` (copy it to Downloads with `cp device_phone.json ~/storage/downloads/`). Also tell me the phone model, the Android version, and whether the phone felt warm.

iPhone: Termux does not exist for iOS. The apps **a-Shell** or **Pythonista** can run the script if numpy is available; tell me which you have and I will adapt the instructions.

What the numbers will and will not mean: they are client-step times on a phone CPU (a single run on one phone, a small proxy for a constrained IoT device). They are not energy measurements and not a deployment on a real IoT device, and the paper will say so.

## Done 2026-11-01
Run on one Samsung Galaxy S23 Ultra (SM-S918B, Android 16); raw result in results/device/phone.json, table in paper/generated/tab_device.tex (Supplement), macros in paper/generated/numbers_device.tex. See docs/disclosures.md.
