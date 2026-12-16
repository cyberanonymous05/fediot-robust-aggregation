"""Server-side aggregation latency of every rule (n=20 updates, one round), single thread, plus the client benchmark on
this host. Writes results/host_bench.json. NOT device numbers. Usage: VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I scripts/bench_host.py"""
import json, platform, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedq import defenses as D

rules = dict(fedavg=D.fedavg, median=D.median, trimmed_mean=D.trimmed_mean, multikrum=D.multikrum, bulyan=D.bulyan,
             cclip=D.centered_clipping, rfa=D.geometric_median, fltrust=D.fltrust, flame=D.flame_lite,
             bk_cclip=D.bucketing(D.centered_clipping), bk_rfa=D.bucketing(D.geometric_median))
rng = np.random.default_rng(0)
out = {"host": platform.platform(), "n_updates": 20, "reps": 30, "ms": {}}
for d in (6597, 9603, 100_000):
    u = rng.normal(size=(20, d)); w = np.ones(20) / 20; info = {"root_update": rng.normal(size=d), "noise": np.zeros(20)}
    out["ms"][str(d)] = {}
    for name, f in rules.items():
        f(u, w, info, {})   # warm-up
        t = []
        for _ in range(out["reps"]):
            s = time.perf_counter(); f(u, w, info, {}); t.append(time.perf_counter() - s)
        out["ms"][str(d)][name] = {"median": round(float(np.median(t)) * 1e3, 3), "p90": round(float(np.percentile(t, 90)) * 1e3, 3)}
(ROOT / "results" / "host_bench.json").write_text(json.dumps(out, indent=1))
for d, r in out["ms"].items():
    print(d, {k: v["median"] for k, v in r.items()})
