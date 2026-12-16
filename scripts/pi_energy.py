"""Energy and working memory of one local epoch on a Raspberry Pi 5, from the board's power-management IC. Descriptive: no hypothesis.
Runs on the Pi next to pi_client.py (numpy only, one thread):
  OMP_NUM_THREADS=1 python3 pi_energy.py --data phone_iot23.npz --clients 2,4,5 --out energy_iot23.json
Idle and busy phases alternate; a busy phase trains one local epoch of each listed client on its real rows, in a loop, with the training
code of the federation client. Power is the sum of V x I over the rails that `vcgencmd pmic_read_adc` reports. It omits the PMIC's own
conversion losses and the 5 V input and USB rail, so it is below wall power and the energy derived from it is a lower bound.
Energy per epoch = (mean busy power - mean idle power) x median epoch time. Working memory = tracemalloc peak during one epoch."""
import argparse, json, platform, re, subprocess, threading, time, tracemalloc
import numpy as np
from pi_client import train

RAIL = re.compile(r"^\s*(\S+)_([AV])\s+(?:current|volt)\(\d+\)=([0-9.]+)[AV]")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def pmic_w():
    amps, volts = {}, {}
    for line in sh("vcgencmd pmic_read_adc").splitlines():
        m = RAIL.match(line)
        if m:
            (amps if m.group(2) == "A" else volts)[m.group(1)] = float(m.group(3))
    return sum(amps[k] * volts[k] for k in amps if k in volts)


def init(dims, rng):
    return [(rng.normal(0, np.sqrt(2 / a), (b, a)).astype(np.float32), np.zeros(b, np.float32)) for a, b in zip(dims[:-1], dims[1:])]


def phase(kind, seconds, work):
    samples, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            samples.append(pmic_w())
            stop.wait(0.5)

    th = threading.Thread(target=sampler)
    th.start()
    t0, epochs = time.perf_counter(), []
    while time.perf_counter() - t0 < seconds:
        if work is None:
            time.sleep(0.5)
        else:
            epochs.extend(work())
    stop.set(); th.join()
    return {"kind": kind, "seconds": time.perf_counter() - t0, "mean_w": float(np.mean(samples)), "sd_w": float(np.std(samples)),
            "n_samples": len(samples), "epochs": len(epochs), "epoch_ms_median": float(np.median(epochs)) * 1e3 if epochs else None,
            "temp_end": sh("vcgencmd measure_temp"), "throttled_end": sh("vcgencmd get_throttled")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--clients", required=True)
    ap.add_argument("--hidden", default="64,32"); ap.add_argument("--classes", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--phase-seconds", type=int, default=120); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--seed", type=int, default=480)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.data)
    ids = [int(c) for c in a.clients.split(",")]
    xy = {c: (z[f"x{c}"].astype(np.float32), z[f"y{c}"].astype(np.int64)) for c in ids}
    dims = [xy[ids[0]][0].shape[1], *[int(h) for h in a.hidden.split(",")], a.classes]
    rng = np.random.default_rng(a.seed)
    start = init(dims, rng)

    def one(c, r):
        x, y = xy[c]
        layers = [(w.copy(), b.copy()) for w, b in start]
        return train(layers, x, y, a.epochs, a.bs, a.lr, np.random.default_rng([a.seed, r, c]))

    def work():
        times = []
        for c in ids:
            t0 = time.perf_counter(); one(c, len(times)); times.append(time.perf_counter() - t0)
        return times

    mem = {}
    for c in ids:
        tracemalloc.start(); one(c, 0); mem[c] = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    res = {"device": sh("tr -d '\\0' < /proc/device-tree/model"), "os": sh("grep PRETTY_NAME /etc/os-release"), "kernel": platform.release(),
           "python": platform.python_version(), "numpy": np.__version__, "cpu_max_mhz": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"),
           "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), "temp_start": sh("vcgencmd measure_temp"),
           "throttled_start": sh("vcgencmd get_throttled"), "data": a.data, "clients": ids, "rows": {c: int(len(xy[c][1])) for c in ids}, "dims": dims,
           "phase_seconds": a.phase_seconds, "reps": a.reps, "power_source": "vcgencmd pmic_read_adc, sum of V*I over rails (excludes PMIC losses and 5 V rail)",
           "working_memory_bytes": {str(c): int(m) for c, m in mem.items()}, "working_memory_bytes_median": float(np.median(list(mem.values())))}
    phase("warmup", 15, work)
    res["phases"] = []
    for r in range(a.reps):
        for kind in ("idle", "busy"):
            p = phase(kind, a.phase_seconds, None if kind == "idle" else work)
            res["phases"].append(p)
            print(kind, r, round(p["mean_w"], 3), "W", p["epochs"], "epochs", p["temp_end"], p["throttled_end"], flush=True)
    idle = np.mean([p["mean_w"] for p in res["phases"] if p["kind"] == "idle"])
    busy = np.mean([p["mean_w"] for p in res["phases"] if p["kind"] == "busy"])
    t_ep = float(np.median([p["epoch_ms_median"] for p in res["phases"] if p["kind"] == "busy"])) / 1e3
    res.update(idle_w=float(idle), busy_w=float(busy), epoch_s_median=t_ep, marginal_mj_per_epoch=float((busy - idle) * t_ep * 1e3),
               total_mj_per_epoch=float(busy * t_ep * 1e3), temp_end=sh("vcgencmd measure_temp"), throttled_end=sh("vcgencmd get_throttled"))
    open(a.out, "w").write(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("idle_w", "busy_w", "epoch_s_median", "marginal_mj_per_epoch", "working_memory_bytes_median", "throttled_end")}), flush=True)


if __name__ == "__main__":
    main()
