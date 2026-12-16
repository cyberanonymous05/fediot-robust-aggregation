"""ARM64 instruction counts of one federated client round (proxy for the Raspberry Pi run; docs/device_benchmark.md).

client_step.c is cross-compiled for aarch64 (the Raspberry Pi 4 instruction set, gcc -O2, NEON auto-vectorisation allowed)
and executed under qemu-aarch64 with one instruction per translation block, so the number of 'Trace' lines is the exact
number of ARM instructions executed. Phase 1 minus phase 0 is local training; phase 2 minus phase 1 is quantisation plus
bit packing. Counts at 64 and 128 rows must differ by exactly one batch (linearity check); counts for a client with the
dataset's mean number of training rows are then extrapolated from the per-batch count.

What is exact: instruction counts, payload bytes, static working set. What is modelled: time = instructions / (IPC * f)
for an assumed IPC range at the Pi 4 clock of 1.5 GHz. IPC is NOT measured here, so the time columns are a range from
stated assumptions, not a device measurement. No energy figure is given: no verified power numbers are available.
Usage: python3 -I scripts/device_sim/run_arm_count.py  -> results/device/arm_count.json"""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BIN = Path("/tmp/arm_client_step")
DATASETS = {"N-BaIoT": ("nbaiot", 115), "IoT-23": ("iot23", 67), "MedBIoT": ("medbiot", 100)}
BITS = (2, 4, 8, 16)
IPC_RANGE, F_HZ, BATCH = (0.8, 2.0), 1.5e9, 64
X_BYTES, Y_BYTES = 4096 * 128 * 4, 4096 * 4          # the dataset buffers of client_step.c: streamed from flash on a device


def build():
    subprocess.run(["aarch64-linux-gnu-gcc", "-O2", "-static", "-march=armv8-a", "-o", str(BIN), str(HERE / "client_step.c"), "-lm"], check=True)


def count(args):
    phase, n_in, rows, bits = args
    p = subprocess.Popen(["qemu-aarch64", "-singlestep", "-d", "exec", "-D", "/dev/stdout", str(BIN), str(phase), str(n_in), str(rows), str(bits)],
                         stdout=subprocess.PIPE, text=True, errors="replace")
    n, info = 0, ""
    for line in p.stdout:
        if line.startswith("Trace"):
            n += 1
        elif line.startswith("phase="):
            info = line.strip()
    p.wait()
    return args, n, dict(kv.split("=") for kv in info.split())


def main():
    build()
    jobs = []
    for _, (ds, n_in) in DATASETS.items():
        jobs += [(0, n_in, BATCH, 4), (1, n_in, BATCH, 4), (1, n_in, 2 * BATCH, 4)] + [(2, n_in, BATCH, b) for b in BITS]
    with ThreadPoolExecutor(8) as ex:
        res = {a: (n, i) for a, n, i in ex.map(count, jobs)}
    out = {}
    for name, (ds, n_in) in DATASETS.items():
        man = json.loads((ROOT / "data" / "processed" / f"{ds}_manifest.json").read_text())
        rows = man["train_rows"] / man["n_clients"]
        p0, p1a, p1b = res[(0, n_in, BATCH, 4)][0], res[(1, n_in, BATCH, 4)][0], res[(1, n_in, 2 * BATCH, 4)][0]
        per_batch = p1b - p1a
        train_fixed = p1a - p0 - per_batch                 # per-run constants of phase 1 (zero if the loop is exactly linear)
        train_epoch = per_batch * int(rows // BATCH) + train_fixed
        rec = {"n_in": n_in, "mean_client_train_rows": rows, "batches_per_epoch": int(rows // BATCH),
               "insn_per_batch": per_batch, "insn_nonlinear_residual": train_fixed, "insn_train_epoch": train_epoch, "bits": {}}
        for b in BITS:
            n2, info = res[(2, n_in, BATCH, b)]
            quant = n2 - p1a
            ram = int(info["static_ram_bytes"]) - X_BYTES - Y_BYTES
            tot = train_epoch + quant
            rec["bits"][b] = {"insn_quant_pack": quant, "payload_bytes": int(info["packed_bytes"]), "insn_round_total": tot,
                              "quant_share_of_round": quant / tot,
                              "modelled_seconds_at_1p5GHz": [tot / (ipc * F_HZ) for ipc in (IPC_RANGE[1], IPC_RANGE[0])]}
        rec["working_set_bytes_without_dataset"] = ram
        out[name] = rec
        print(f"{name}: train epoch {train_epoch / 1e6:.0f}M insn ({per_batch / 1e6:.2f}M/batch, nonlinear residual {train_fixed}), "
              f"working set {ram / 1024:.0f} KB; " + "; ".join(f"{b}-bit quant+pack {rec['bits'][b]['insn_quant_pack'] / 1e6:.2f}M insn, "
              f"{rec['bits'][b]['payload_bytes']} B" for b in BITS), flush=True)
    out["_method"] = {"compiler": "aarch64-linux-gnu-gcc -O2 -march=armv8-a", "emulator": "qemu-aarch64 -singlestep -d exec",
                      "ipc_range_assumed": IPC_RANGE, "clock_hz_assumed": F_HZ,
                      "note": "instruction counts exact; time modelled from assumed IPC and clock; not a device measurement; no energy claimed"}
    (ROOT / "results" / "device").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "device" / "arm_count.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
