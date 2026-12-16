"""Host-side cost proxy (NOT device measurements): parameter count, MACs, uplink payload bytes per bit-width,
and single-thread quantize+dequantize time on this machine. Reported as a proxy only; on-device numbers need
the Raspberry Pi 4 / phone."""
import json, platform, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedq.fl import make_model, get_params
from fedq.quant import quantize_update

out = {"host": platform.platform(), "python": platform.python_version(), "numpy": np.__version__, "models": {}}
for name, n_in, n_out, hid in (("nbaiot_family_mlp", 115, 3, (64, 32)), ("iot23_behavior_mlp", 67, 5, (64, 32))):
    m = make_model(n_in, n_out, hid)
    layers = get_params(m)
    dims = [n_in, *hid, n_out]
    macs = sum(a * b for a, b in zip(dims[:-1], dims[1:]))
    rec = {"params": int(sum(p.size for p in layers)), "macs_per_sample": int(macs), "payload_bytes": {}, "quant_ms": {}}
    for bits in (2, 4, 8, 16, 32):
        if bits == 32:
            rec["payload_bytes"][bits] = rec["params"] * 4
            continue
        q = quantize_update(layers, [bits] * len(layers))
        rec["payload_bytes"][bits] = int(q[2])
        t = []
        for _ in range(200):
            s = time.perf_counter(); quantize_update(layers, [bits] * len(layers)); t.append(time.perf_counter() - s)
        rec["quant_ms"][bits] = round(float(np.median(t)) * 1e3, 4)
    out["models"][name] = rec
(ROOT / "results" / "host_proxy.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
