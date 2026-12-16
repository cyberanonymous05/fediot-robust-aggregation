# Device benchmark: how to get real Raspberry Pi 4 / phone numbers

Single file, numpy only: `scripts/device_bench.py`. It measures one local training epoch of each study model, quantization plus real bit packing at 2/4/8/16 bits, payload bytes, peak memory, temperature and throttling flags. Synthetic rows are used (timing does not depend on values), so no dataset has to be copied.

## Raspberry Pi 4 (Raspberry Pi OS)
```
sudo apt update && sudo apt install -y python3-numpy
scp scripts/device_bench.py pi@<pi-ip>:~/
ssh pi@<pi-ip>
# idle, powered by the official supply, ideally with a heatsink/fan; wait until `vcgencmd measure_temp` is below 55 C
for i in 1 2 3; do OMP_NUM_THREADS=1 python3 device_bench.py --name pi4_run$i --out device_pi4_run$i.json; sleep 60; done
vcgencmd get_throttled     # 0x0 means no throttling or under-voltage happened
```
Copy the three JSON files back into `htfhq/results/device/` (`scp pi@<pi-ip>:device_pi4_run*.json results/device/`).

## Android phone (Termux from F-Droid, not the Play Store build)
```
pkg install python python-numpy
# copy device_bench.py to the phone (adb push / cloud / USB), then
OMP_NUM_THREADS=1 python device_bench.py --name phone_<model> --out device_phone_<model>.json
```
Charge above 50%, screen on, battery saver off, airplane mode optional. Run three times, minutes apart. Copy the JSON files to `results/device/`.

## Optional: energy
With a USB power meter (any inline USB-C meter) record Wh before and after `--reps 200` runs and report the difference divided by the number of epochs. Do not estimate energy from timings.

## What the paper does with it
`scripts/make_device_table.py` reads every `results/device/*.json` (the Mac file is labelled "host", never "device"), reports median and p10-p90 over runs, and writes `paper/generated/tab_device.tex`. The paper then states real client-side compute and packing costs per bit-width next to the payload savings. Nothing is estimated or extrapolated.
Notes: report the OS image, power supply and cooling in the paper; discard runs where `get_throttled` is not 0x0 or report them separately.

## Proxy used when no device is available (2026-10-27)
No Raspberry Pi or phone was available, so `scripts/device_sim/run_arm_count.py` was added: `client_step.c` (one client round of the study MLP in plain C: forward and backward pass, SGD, per-layer quantisation and bit packing) is cross-compiled for aarch64 with `gcc -O2 -march=armv8-a` and executed under `qemu-aarch64 -singlestep -d exec`, one instruction per translation block, so the count is exact. Result: `results/device/arm_count.json`.
What this is: exact ARM instruction counts per local epoch and per quantise-and-pack step at 2, 4, 8 and 16 bits, exact payload bytes, and the static working set of the C implementation (padded to 128 inputs, so an upper bound; `scripts/mcu_budget.py` gives the analytic figure).
What this is not: a device measurement. Time in the JSON is instructions / (IPC x 1.5 GHz) for an assumed IPC of 0.8 to 2.0 and must be reported as a modelled range. No energy figure is given (no verified power numbers). Counts for a client with the dataset's mean number of training rows are extrapolated from per-batch counts; the check at 64 and 128 rows shows a non-linear residual below 0.01%. The wording for any paper: "ARM64 instruction counts of one client round under emulation, with modelled time", never "measured on a Raspberry Pi".
