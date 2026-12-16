"""Self-contained client-side cost benchmark for a constrained device (Raspberry Pi, Android/Termux, laptop).
Needs only Python 3 and numpy; copy this single file to the device. Measures, for the two MLPs of the study
(115-64-32-3, 67-64-32-5, 39-64-32-8, 100-64-32-4): one local training epoch (batch 64, SGD) on synthetic standardized rows, quantization
plus real bit packing of the update at 2/4/8/16 bits, update payload bytes, peak memory and basic device info.
Timings are independent of data values, so synthetic rows are used (no dataset has to be copied).
Usage:  OMP_NUM_THREADS=1 python3 device_bench.py --name pi4 [--rows 1500] [--reps 20] [--out device_pi4.json]
Run it with the device idle, plugged in, and (on a Pi) cooled; note the temperature printed at start and end."""
import argparse, json, os, platform, resource, subprocess, sys, time
import numpy as np


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def device_info():
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__,
            "cpu_count": os.cpu_count(), "omp_threads": os.environ.get("OMP_NUM_THREADS")}
    try:
        txt = open("/proc/cpuinfo").read()
        info["cpu_model"] = next((l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith(("model name", "Model", "Hardware"))), "")
        info["device_tree_model"] = open("/proc/device-tree/model").read().strip("\x00\n")
        info["mem_total_kb"] = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")))
    except Exception:
        info["cpu_model"] = sh("sysctl -n machdep.cpu.brand_string")
    info["temp_start"] = sh("vcgencmd measure_temp") or sh("cat /sys/class/thermal/thermal_zone0/temp")
    info["throttled"] = sh("vcgencmd get_throttled")
    info["governor"] = sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    info["cur_freq_khz"] = sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return info


def init(dims, rng):
    return [(rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)) for a, b in zip(dims[:-1], dims[1:])]


def train_epoch(params, x, y, lr=0.2, bs=64):
    n = len(x)
    for i in range(0, n, bs):
        xb, yb = x[i:i + bs], y[i:i + bs]
        acts = [xb]
        for j, (W, b) in enumerate(params):
            z = acts[-1] @ W + b
            acts.append(np.maximum(z, 0) if j < len(params) - 1 else z)
        z = acts[-1]; z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = p; g[np.arange(len(yb)), yb] -= 1; g /= len(yb)
        for j in range(len(params) - 1, -1, -1):
            W, b = params[j]
            gW, gb = acts[j].T @ g, g.sum(0)
            if j > 0:
                g = (g @ W.T) * (acts[j] > 0)
            params[j] = (W - lr * gW, b - lr * gb)
    return params


def quantize_pack(layers, bits):
    """Min-max uniform quantization with real bit packing; returns payload bytes."""
    total = 0
    for w in layers:
        w = w.ravel().astype(np.float64); lo, hi = w.min(), w.max(); lv = (1 << bits) - 1
        s = (hi - lo) / lv if hi > lo else 1.0
        q = np.clip(np.rint((w - lo) / s), 0, lv)
        if bits == 16:
            buf = q.astype(np.uint16).tobytes()
        elif bits == 8:
            buf = q.astype(np.uint8).tobytes()
        else:
            per = 8 // bits; pad = (-len(q)) % per
            qq = np.concatenate([q, np.zeros(pad)]).astype(np.uint8).reshape(-1, per)
            out = np.zeros(len(qq), np.uint8)
            for k in range(per):
                out |= qq[:, k] << (bits * k)
            buf = out.tobytes()
        total += len(buf) + 8
    return total


def timeit(f, reps):
    t = []
    for _ in range(reps):
        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    t = np.array(t) * 1e3
    return {"median_ms": float(np.median(t)), "p10_ms": float(np.percentile(t, 10)), "p90_ms": float(np.percentile(t, 90)), "reps": reps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="device"); ap.add_argument("--rows", type=int, default=1500)
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {"name": a.name, "info": device_info(), "rows": a.rows, "models": {}}
    for tag, dims in (("nbaiot_family_mlp", [115, 64, 32, 3]), ("iot23_behavior_mlp", [67, 64, 32, 5]),
                      ("ciciot_family_mlp", [39, 64, 32, 8]), ("medbiot_family_mlp", [100, 64, 32, 4])):
        x = rng.normal(size=(a.rows, dims[0])).astype(np.float32); y = rng.integers(0, dims[-1], a.rows)
        params = init(dims, rng)
        rec = {"params": int(sum(W.size + b.size for W, b in params)), "train_epoch": timeit(lambda: train_epoch([(W.copy(), b.copy()) for W, b in params], x, y), a.reps),
               "quantize_pack": {}, "payload_bytes": {}}
        layers = [t for W, b in params for t in (W, b)]   # one tensor per weight matrix and bias, as in the simulator
        for bits in (2, 4, 8, 16):
            rec["quantize_pack"][str(bits)] = timeit(lambda: quantize_pack(layers, bits), max(a.reps, 50))
            rec["payload_bytes"][str(bits)] = quantize_pack(layers, bits)
        rec["payload_bytes"]["32"] = rec["params"] * 4
        res["models"][tag] = rec
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["peak_rss_mb"] = ru / 1e6 if sys.platform == "darwin" else ru / 1e3
    res["info"]["temp_end"] = sh("vcgencmd measure_temp") or sh("cat /sys/class/thermal/thermal_zone0/temp")
    res["info"]["throttled_end"] = sh("vcgencmd get_throttled")
    out = a.out or f"device_{a.name}.json"
    open(out, "w").write(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
